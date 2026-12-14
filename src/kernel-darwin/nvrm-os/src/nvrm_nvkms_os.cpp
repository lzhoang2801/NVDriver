//
// nvrm_nvkms_os.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <stdarg.h>
#include <string.h>

#include <libkern/libkern.h>
#include <libkern/OSAtomic.h>
#include <libkern/OSDebug.h>
#include <libkern/copyio.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/acpi/IOACPIPlatformDevice.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSNumber.h>
#include <kern/clock.h>
#include <kern/thread.h>
#include <kern/thread_call.h>
#include <kern/sched_prim.h>

#include "NVRMOpen/NVRMOpenInternal.hpp"

extern "C" {
#include <os-interface.h>
#include <nvidia-modeset-os-interface.h>
#include <nv-modeset-interface.h>
}

struct nvkms_ref_ptr {
    void *ptr;
    int32_t refCount;
};

struct nvkms_timer_t {
    IOSimpleLock *stateLock;
    thread_call_t call;
    nvkms_timer_proc_t *proc;
    void *dataPtr;
    struct nvkms_ref_ptr *refPtr;
    NvU32 dataU32;
    bool selfFree;
    bool canceled;
    bool complete;
    bool ownerFreed;
};

struct nvkms_sema_t {
    IOLock *lock;
    int32_t count;
};

// KAPI reports head and layer but no submission cookie. Fence both queues at arm time.
struct NVKMSFlipQueue {
    uint64_t queued;
    uint64_t dequeued;
    uint64_t cutoff[NVKMS_KAPI_MAX_HEADS];
    uint64_t epoch[NVKMS_KAPI_MAX_HEADS];

    void arm(uint32_t head, uint64_t generation) {
        cutoff[head] = queued;
        epoch[head] = generation;
    }

    void noteQueued(uint64_t origin) {
        ++queued;
        if (origin) {
            for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
                if (origin < epoch[h]) {
                    cutoff[h] = queued;
                }
            }
        }
    }

    bool current(uint32_t head) const { return dequeued > cutoff[head]; }
};

struct nvkms_per_open {
    nvkms_per_open *next;
    NVKMSFlipQueue flips;
    uint32_t primaryHwHead[NVKMS_KAPI_MAX_HEADS];
    void *nvkmsData;
    struct NvKmsKapiDevice *kapiDevice;
    IOSimpleLock *eventLock;
    thread_call_t eventCall;
    bool eventPending;
    bool eventRunning;
    bool closing;
};

static nvkms_per_open *gKapiOpens = nullptr;

static void nvkmsDestroyTimerObj(nvkms_timer_t *timer) {
    if (timer == nullptr) {
        return;
    }
    if (timer->call != nullptr) {
        thread_call_free(timer->call);
    }
    if (timer->stateLock != nullptr) {
        IOSimpleLockFree(timer->stateLock);
    }
    IOFree(timer, sizeof(nvkms_timer_t));
}

static void nvkmsEventQueueWorker(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p1;
    auto *popen = static_cast<nvkms_per_open *>(p0);
    if (popen == nullptr || popen->eventLock == nullptr) {
        return;
    }

    for (;;) {
        const IOInterruptState s0 = IOSimpleLockLockDisableInterrupt(popen->eventLock);
        if (popen->closing || !popen->eventPending || popen->kapiDevice == nullptr) {
            popen->eventPending = false;
            popen->eventRunning = false;
            const bool wake = popen->closing;
            auto *event = &popen->eventRunning;
            IOSimpleLockUnlockEnableInterrupt(popen->eventLock, s0);
            if (wake) {
                thread_wakeup(event);
            }
            return;
        }
        popen->eventPending = false;
        struct NvKmsKapiDevice *dev = popen->kapiDevice;
        IOSimpleLockUnlockEnableInterrupt(popen->eventLock, s0);

        nvKmsKapiHandleEventQueueChange(dev);
    }
}

static void nvkmsTimerTrampoline(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p1;
    auto *timer = static_cast<nvkms_timer_t *>(p0);
    if (timer == nullptr || timer->stateLock == nullptr) {
        return;
    }

    IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
    if (kmsLock != nullptr) {
        IOLockLock(kmsLock);
        const IOInterruptState s0 = IOSimpleLockLockDisableInterrupt(timer->stateLock);
        const bool canceled = timer->canceled;
        nvkms_timer_proc_t *proc = timer->proc;
        void *dataPtr = timer->dataPtr;
        struct nvkms_ref_ptr *refPtr = timer->refPtr;
        const NvU32 dataU32 = timer->dataU32;
        IOSimpleLockUnlockEnableInterrupt(timer->stateLock, s0);

        if (!canceled && proc != nullptr) {
            if (refPtr != nullptr) {
                void *livePtr = nvkms_dec_ref(refPtr);
                if (livePtr != nullptr) {
                    proc(livePtr, dataU32);
                }
            } else {
                proc(dataPtr, dataU32);
            }
        } else if (refPtr != nullptr) {
            (void)nvkms_dec_ref(refPtr);
        }
        IOLockUnlock(kmsLock);
    } else {
        const IOInterruptState s0 = IOSimpleLockLockDisableInterrupt(timer->stateLock);
        struct nvkms_ref_ptr *refPtr = timer->refPtr;
        IOSimpleLockUnlockEnableInterrupt(timer->stateLock, s0);
        if (refPtr != nullptr) {
            (void)nvkms_dec_ref(refPtr);
        }
    }

    const IOInterruptState s1 = IOSimpleLockLockDisableInterrupt(timer->stateLock);
    timer->complete = true;
    const bool doFree = timer->selfFree || timer->ownerFreed;
    IOSimpleLockUnlockEnableInterrupt(timer->stateLock, s1);

    if (doFree) {
        nvkmsDestroyTimerObj(timer);
    }
}

extern "C" {

NvBool nvkms_test_fail_alloc_core_channel(enum NvKmsFailAllocCoreChannelMethod method) {
    (void)method;
    return NV_FALSE;
}
enum NvKmsFrlRateForce nvkms_force_frl_rate(void) { return NVKMS_FRL_RATE_FORCE_NONE; }
NvBool nvkms_conceal_vrr_caps(void) { return NV_FALSE; }
NvBool nvkms_enhanced_pcon_support(void) { return NV_FALSE; }
NvBool nvkms_output_rounding_fix(void) { return NV_TRUE; }
NvBool nvkms_disable_hdmi_frl(void) { return NV_FALSE; }
NvBool nvkms_disable_vrr_memclk_switch(void) { return NV_FALSE; }
NvBool nvkms_hdmi_deepcolor(void) { return NV_TRUE; }
NvU32 nvkms_max_output_color_bpc(void) { return 12; }
NvBool nvkms_opportunistic_display_sync(void) { return NV_TRUE; }
enum NvKmsDebugForceColorSpace nvkms_debug_force_color_space(void) { return NVKMS_DEBUG_FORCE_COLOR_SPACE_NONE; }
NvBool nvkms_enable_overlay_layers(void) { return NV_TRUE; }
NvBool nvkms_opportunistic_flip_sync(void) { return NV_TRUE; }
NvBool nvkms_debug_logging(void) { return NVRMOpenRegistry::gDebugLogging ? NV_TRUE : NV_FALSE; }
void nvkms_extcon_report_hdmi(NvBool state) { (void)state; }
void nvkms_extcon_report_hdmi_audio(NvBool state) { (void)state; }

void nvkms_call_rm(void *ops) {
    if (ops != nullptr) {
        rm_kernel_rmapi_op(nullptr, ops);
    }
}

void *nvkms_alloc(size_t size, NvBool zero) {
    if (size == 0) {
        return nullptr;
    }
    return zero ? IOMallocZero(static_cast<vm_size_t>(size)) : IOMalloc(static_cast<vm_size_t>(size));
}

void nvkms_free(void *ptr, size_t size) {
    if (ptr != nullptr && size > 0) {
        IOFree(ptr, static_cast<vm_size_t>(size));
    }
}

void *nvkms_memset(void *ptr, NvU8 c, size_t size) { return memset(ptr, static_cast<int>(c), size); }
void *nvkms_memcpy(void *dst, const void *src, size_t n) { return memcpy(dst, src, n); }
void *nvkms_memmove(void *dst, const void *src, size_t n) { return memmove(dst, src, n); }
int nvkms_memcmp(const void *s1, const void *s2, size_t n) { return memcmp(s1, s2, n); }
size_t nvkms_strlen(const char *s) { return strlen(s); }
int nvkms_strcmp(const char *s1, const char *s2) { return strcmp(s1, s2); }

void nvkms_usleep(NvU64 usec) { os_delay_us(static_cast<NvU32>(usec)); }

NvU64 nvkms_get_usec(void) { return os_get_monotonic_time_ns() / 1000ULL; }

struct NVRMKernelCopyinSlot {
    thread_t thread;
    uintptr_t addr;
    size_t size;
};

static constexpr uint32_t kNVRMMaxCopyinSlots = 8U;
static IOSimpleLock *gCopyinLock = nullptr;
static NVRMKernelCopyinSlot gCopyinSlots[kNVRMMaxCopyinSlots] {};

static uint64_t gDeferredEpoch = 1;
static uint64_t gDispatchEpoch = 0;

struct NVKMSDeferredTimerItem {
    uint64_t epoch;
    nvkms_timer_proc_t *proc;
    struct nvkms_ref_ptr *refPtr;
    NvU32 dataU32;
    NvU64 usec;
};

static constexpr uint32_t kNVKMSDeferredQueueCap = 512U;
static IOSimpleLock *gDeferredLock = nullptr;
static thread_call_t gDeferredCall = nullptr;
static NVKMSDeferredTimerItem gDeferredRing[kNVKMSDeferredQueueCap] {};
static uint32_t gDeferredHead = 0;
static uint32_t gDeferredTail = 0;
static uint32_t gDeferredCount = 0;
static bool gDeferredDraining = false;
static bool gDeferredClosing = false;

static nvkms_timer_handle_t *allocNvkmsTimerCommon(
    nvkms_timer_proc_t *proc, void *dataPtr, struct nvkms_ref_ptr *refPtr, NvU32 dataU32, NvU64 usec, bool selfFree);

static void nvkmsDeferredTimerWorker(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p0;
    (void)p1;
    if (gDeferredLock == nullptr) {
        return;
    }

    for (;;) {
        NVKMSDeferredTimerItem item {};
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(gDeferredLock);
        if (gDeferredCount == 0U) {
            gDeferredDraining = false;
            IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);
            return;
        }
        item = gDeferredRing[gDeferredHead];
        gDeferredRing[gDeferredHead] = NVKMSDeferredTimerItem {};
        gDeferredHead = (gDeferredHead + 1U) % kNVKMSDeferredQueueCap;
        gDeferredCount--;
        IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);

        if (item.usec != 0ULL) {
            nvkms_timer_handle_t *h =
                allocNvkmsTimerCommon(item.proc, nullptr, item.refPtr, item.dataU32, item.usec, true);
            if (h == nullptr && item.refPtr != nullptr) {
                IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
                if (kmsLock != nullptr) {
                    IOLockLock(kmsLock);
                    (void)nvkms_dec_ref(item.refPtr);
                    IOLockUnlock(kmsLock);
                } else {
                    (void)nvkms_dec_ref(item.refPtr);
                }
            }
            continue;
        }

        IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
        if (kmsLock != nullptr) {
            IOLockLock(kmsLock);
            gDispatchEpoch = item.epoch;
            if (item.refPtr != nullptr) {
                void *livePtr = nvkms_dec_ref(item.refPtr);
                if (livePtr != nullptr && item.proc != nullptr) {
                    item.proc(livePtr, item.dataU32);
                }
            } else if (item.proc != nullptr) {
                item.proc(nullptr, item.dataU32);
            }
            gDispatchEpoch = 0;
            IOLockUnlock(kmsLock);
        } else if (item.refPtr != nullptr) {
            (void)nvkms_dec_ref(item.refPtr);
        }
    }
}
}

namespace NVRMOpenRegistry {

static nvkms_per_open *findKapiOpenLocked(struct NvKmsKapiDevice *device) {
    for (auto *open = gKapiOpens; open; open = open->next) {
        if (open->kapiDevice == device) {
            return open;
        }
    }
    return nullptr;
}

uint32_t getNvkmsPrimaryHwHead(struct NvKmsKapiDevice *device, uint32_t apiHead) {
    if (!device || apiHead >= NVKMS_KAPI_MAX_HEADS) {
        return NV_INVALID_HEAD;
    }
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    return open && !open->closing ? open->primaryHwHead[apiHead] : NV_INVALID_HEAD;
}

bool armNvkmsFlip(struct NvKmsKapiDevice *device, uint32_t head) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    if (!open || open->closing) {
        return false;
    }
    open->flips.arm(head, __atomic_add_fetch(&gDeferredEpoch, 1ULL, __ATOMIC_ACQ_REL));
    return true;
}

bool currentNvkmsFlip(struct NvKmsKapiDevice *device, uint32_t head) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    return open && !open->closing && open->flips.current(head);
}

void stopNvkmsEvents(struct NvKmsKapiDevice *device) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    if (!open) {
        return;
    }
    IOInterruptState state = IOSimpleLockLockDisableInterrupt(open->eventLock);
    open->closing = true;
    open->eventPending = false;
    IOSimpleLockUnlockEnableInterrupt(open->eventLock, state);
    const bool canceled = thread_call_cancel(open->eventCall);
    guard.unlock();

    state = IOSimpleLockLockDisableInterrupt(open->eventLock);
    if (canceled) {
        open->eventRunning = false;
    }
    while (open->eventRunning) {
        assert_wait(&open->eventRunning, THREAD_UNINT);
        IOSimpleLockUnlockEnableInterrupt(open->eventLock, state);
        thread_block(THREAD_CONTINUE_NULL);
        state = IOSimpleLockLockDisableInterrupt(open->eventLock);
    }
    auto *event = &open->eventRunning;
    IOSimpleLockUnlockEnableInterrupt(open->eventLock, state);
    if (canceled) {
        thread_wakeup(event);
    }
}

void initKernelKapiCopyin() {
    if (gCopyinLock == nullptr) {
        gCopyinLock = IOSimpleLockAlloc();
    }
    memset(gCopyinSlots, 0, sizeof(gCopyinSlots));

    if (gDeferredLock == nullptr) {
        gDeferredLock = IOSimpleLockAlloc();
    }
    if (gDeferredCall == nullptr) {
        gDeferredCall = thread_call_allocate(nvkmsDeferredTimerWorker, nullptr);
    }
    memset(gDeferredRing, 0, sizeof(gDeferredRing));
    gDeferredHead = 0;
    gDeferredTail = 0;
    gDeferredCount = 0;
    gDeferredDraining = false;
    gDeferredClosing = false;
}

void shutdownKernelKapiCopyin() {
    if (gDeferredLock != nullptr) {
        const IOInterruptState s0 = IOSimpleLockLockDisableInterrupt(gDeferredLock);
        gDeferredClosing = true;
        IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s0);

        uint32_t waitedMs = 0;
        while (waitedMs < 5000U) {
            const IOInterruptState s = IOSimpleLockLockDisableInterrupt(gDeferredLock);
            const bool busy = (gDeferredCount > 0U || gDeferredDraining);
            IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);
            if (!busy) {
                break;
            }
            IOSleep(1);
            waitedMs++;
        }
    }
    if (gDeferredCall != nullptr) {
        thread_call_cancel(gDeferredCall);
        thread_call_free(gDeferredCall);
        gDeferredCall = nullptr;
    }
    if (gDeferredLock != nullptr) {
        IOSimpleLockFree(gDeferredLock);
        gDeferredLock = nullptr;
    }
    memset(gDeferredRing, 0, sizeof(gDeferredRing));
    gDeferredHead = 0;
    gDeferredTail = 0;
    gDeferredCount = 0;
    gDeferredDraining = false;
    gDeferredClosing = false;

    if (gCopyinLock != nullptr) {
        IOSimpleLockFree(gCopyinLock);
        gCopyinLock = nullptr;
    }
    memset(gCopyinSlots, 0, sizeof(gCopyinSlots));
}

void setKernelKapiCopyinRange(const void *ptr, size_t len) {
    if (gCopyinLock == nullptr) {
        return;
    }
    const thread_t self = current_thread();
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(gCopyinLock);
    int32_t emptyIdx = -1;
    for (uint32_t i = 0; i < kNVRMMaxCopyinSlots; ++i) {
        if (gCopyinSlots[i].thread == self) {
            gCopyinSlots[i].addr = addr;
            gCopyinSlots[i].size = len;
            IOSimpleLockUnlockEnableInterrupt(gCopyinLock, s);
            return;
        }
        if (emptyIdx < 0 && gCopyinSlots[i].thread == nullptr) {
            emptyIdx = static_cast<int32_t>(i);
        }
    }
    if (emptyIdx >= 0) {
        gCopyinSlots[emptyIdx].thread = self;
        gCopyinSlots[emptyIdx].addr = addr;
        gCopyinSlots[emptyIdx].size = len;
    }
    IOSimpleLockUnlockEnableInterrupt(gCopyinLock, s);
}

void clearKernelKapiCopyinRange() {
    if (gCopyinLock == nullptr) {
        return;
    }
    const thread_t self = current_thread();
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(gCopyinLock);
    for (uint32_t i = 0; i < kNVRMMaxCopyinSlots; ++i) {
        if (gCopyinSlots[i].thread == self) {
            gCopyinSlots[i].thread = nullptr;
            gCopyinSlots[i].addr = 0;
            gCopyinSlots[i].size = 0;
            break;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(gCopyinLock, s);
}

bool nvkmsAllocQueryClient(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || !adapter->nvkmsKapiReady || adapter->nvkmsQueryOpen != nullptr) {
        return false;
    }
    IOLock *kmsLock = getNvkmsLock();
    if (kmsLock == nullptr) {
        return false;
    }
    auto *popen = static_cast<nvkms_per_open *>(IOMallocZero(sizeof(nvkms_per_open)));
    if (popen == nullptr) {
        return false;
    }
    auto *allocParams =
        static_cast<struct NvKmsAllocDeviceParams *>(IOMallocZero(sizeof(struct NvKmsAllocDeviceParams)));
    if (allocParams == nullptr) {
        IOFree(popen, sizeof(nvkms_per_open));
        return false;
    }

    const char *verStr = adapter->nvkmsKapiTable.versionString;
    if (verStr != nullptr) {
        strlcpy(allocParams->request.versionString, verStr, sizeof(allocParams->request.versionString));
    }
    allocParams->request.deviceId.rmDeviceId = adapter->rmDeviceInstance;
    allocParams->request.no3d = NV_TRUE;
    allocParams->request.enableConsoleHotplugHandling = NV_FALSE;

    bool ok = false;
    IOLockLock(kmsLock);
    popen->nvkmsData = nvKmsOpen(0, NVKMS_CLIENT_KERNEL_SPACE, popen);
    if (popen->nvkmsData != nullptr) {
        const NvBool ioctlOk = nvKmsIoctl(
            popen->nvkmsData, NVKMS_IOCTL_ALLOC_DEVICE, reinterpret_cast<NvU64>(allocParams), sizeof(*allocParams));
        if (ioctlOk &&
            allocParams->reply.status == NVKMS_ALLOC_DEVICE_STATUS_SUCCESS &&
            allocParams->reply.numDisps > 0) {
            adapter->displayIsGpuL2Coherent = allocParams->reply.displayIsGpuL2Coherent != NV_FALSE;
            adapter->nvkmsQueryOpen = popen;
            adapter->nvkmsQueryDevHandle = allocParams->reply.deviceHandle;
            adapter->nvkmsQueryDispHandle = allocParams->reply.dispHandles[0];
            ok = true;
        } else {
            nvKmsClose(popen->nvkmsData);
            popen->nvkmsData = nullptr;
        }
    }
    IOLockUnlock(kmsLock);

    IOFree(allocParams, sizeof(struct NvKmsAllocDeviceParams));
    if (!ok) {
        IOFree(popen, sizeof(nvkms_per_open));
    }
    return ok;
}

void nvkmsFreeQueryClient(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || adapter->nvkmsQueryOpen == nullptr) {
        return;
    }
    NVScopedLock guard(getNvkmsLock());
    nvkms_per_open *popen = adapter->nvkmsQueryOpen;
    const NvKmsDeviceHandle devHandle = adapter->nvkmsQueryDevHandle;
    adapter->nvkmsQueryOpen = nullptr;
    adapter->nvkmsQueryDevHandle = 0;
    adapter->nvkmsQueryDispHandle = 0;
    if (popen->nvkmsData != nullptr) {
        if (devHandle != 0) {
            NvKmsFreeDeviceParams freeParams {};
            freeParams.request.deviceHandle = devHandle;
            (void)nvKmsIoctl(
                popen->nvkmsData, NVKMS_IOCTL_FREE_DEVICE, reinterpret_cast<NvU64>(&freeParams), sizeof(freeParams));
        }
        nvKmsClose(popen->nvkmsData);
    }
    guard.unlock();
    IOFree(popen, sizeof(nvkms_per_open));
}

template <typename Params> static bool displayIoctlLocked(NVRMOpenAdapter *adapter, NvU32 cmd, Params &params) {
    auto *client = adapter->nvkmsQueryOpen;
    if (!client ||
        !client->nvkmsData ||
        !adapter->nvkmsQueryDevHandle ||
        !adapter->nvkmsQueryDispHandle ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return false;
    }
    params.request.deviceHandle = adapter->nvkmsQueryDevHandle;
    params.request.dispHandle = adapter->nvkmsQueryDispHandle;
    return nvKmsIoctl(client->nvkmsData, cmd, reinterpret_cast<NvU64>(&params), sizeof(params));
}

static bool ownsPanelLocked(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display) {
    NvKmsQueryDispParams disp {};
    const auto id = nvNvU32ToDpyId(display);
    if (!displayIoctlLocked(adapter, NVKMS_IOCTL_QUERY_DISP, disp) || !nvDpyIdIsInDpyIdList(id, disp.reply.validDpys)) {
        return false;
    }
    // Fixed routes have no mux state. A switchable route must positively identify the discrete owner.
    if (!nvDpyIdIsInDpyIdList(id, disp.reply.muxDpys)) {
        return true;
    }
    NvKmsGetMuxStateParams mux {};
    mux.request.dpyId = id;
    return displayIoctlLocked(adapter, NVKMS_IOCTL_GET_MUX_STATE, mux) && mux.reply.state == MUX_STATE_DISCRETE;
}

bool nvkmsOwnsPanel(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display) {
    NVScopedLock guard(getNvkmsLock());
    return ownsPanelLocked(adapter, display);
}

static bool getDpyAttributeLocked(NVRMOpenAdapter *adapter,
                                  NvKmsKapiDisplay display,
                                  NvKmsDpyAttribute attribute,
                                  int64_t *outValue) {
    NvKmsGetDpyAttributeParams params {};
    params.request.dpyId = nvNvU32ToDpyId(display);
    params.request.attribute = attribute;
    if (!displayIoctlLocked(adapter, NVKMS_IOCTL_GET_DPY_ATTRIBUTE, params)) {
        return false;
    }
    *outValue = params.reply.value;
    return true;
}

bool nvkmsQueryDpyAttribute(NVRMOpenAdapter *adapter,
                            NvKmsKapiDisplay displayHandle,
                            enum NvKmsDpyAttribute attribute,
                            int64_t *outValue) {
    IOLock *lock = getNvkmsLock();
    if (!adapter || !displayHandle || !outValue || !lock) {
        return false;
    }
    NVScopedLock guard(lock);
    return getDpyAttributeLocked(adapter, displayHandle, attribute, outValue);
}

static bool probeEdpAuxBacklight(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t *percent) {
    uint8_t cap[4] {};
    uint32_t len = sizeof(cap);
    if (rmDisplayDpAuxNative(adapter, display, 0x0700U, false, cap, &len) != kIOReturnSuccess || len < 4U) {
        return false;
    }
    // VESA eDP 1.2+: rev >= 1, 0x701 bit 0 = TCON_BKLGHT_ADJUST_CAP, 0x702 bit 1 = BRIGHT_AUX_SET_CAP.
    if (cap[0] < 0x01U || (cap[1] & 0x01U) == 0U || (cap[2] & 0x02U) == 0U) {
        return false;
    }
    const bool is16Bit = ((cap[2] & 0x04U) != 0U);
    const bool auxEnCap = ((cap[1] & 0x04U) != 0U);
    uint8_t regs[5] {};
    len = sizeof(regs);
    if (rmDisplayDpAuxNative(adapter, display, 0x0720U, false, regs, &len) != kIOReturnSuccess || len < 4U) {
        return false;
    }
    uint8_t ctrl = regs[0];    // 0x720 EDP_DISPLAY_CTL
    uint8_t modeSet = regs[1]; // 0x721 EDP_BKLGHT_MODE_SET
    uint32_t maxVal = is16Bit ? 65535U : 255U;
    if (is16Bit && len >= 5U && (cap[3] & 0x06U) == 0x04U) {
        const uint32_t pwmBits = regs[4] & 0x1FU; // 0x724 EDP_PWMGEN_BIT_CNT (LSB-aligned)
        if (pwmBits >= 8U && pwmBits < 16U) {
            maxVal = (1U << pwmBits) - 1U;
        }
    }
    uint32_t curVal = is16Bit ? ((static_cast<uint32_t>(regs[2]) << 8) | regs[3]) : regs[2];
    if (curVal > maxVal) {
        curVal = maxVal;
    }
    uint32_t curPct = (curVal * 100U + maxVal / 2U) / maxVal;
    if (curPct == 0U) {
        curPct = 80U;
    } else if (curPct > 100U) {
        curPct = 100U;
    }
    // Select DPCD AUX brightness control mode (bits [1:0] = 0x2) while preserving upper bits.
    if ((modeSet & 0x03U) != 0x02U && (modeSet & 0x03U) != 0x03U) {
        modeSet = static_cast<uint8_t>((modeSet & ~0x03U) | 0x02U);
        uint8_t wMode = modeSet;
        uint32_t wLen = 1U;
        if (rmDisplayDpAuxNative(adapter, display, 0x0721U, true, &wMode, &wLen) != kIOReturnSuccess) {
            return false;
        }
    }
    if (auxEnCap && (ctrl & 0x01U) == 0U) {
        ctrl |= 0x01U; // BACKLIGHT_ENABLE
        uint8_t wCtrl = ctrl;
        uint32_t wLen = 1U;
        (void)rmDisplayDpAuxNative(adapter, display, 0x0720U, true, &wCtrl, &wLen);
    }
    adapter->backlight.backend = kNVRMBacklightEdpAux;
    adapter->backlight.display = display;
    adapter->backlight.edpAux16Bit = is16Bit;
    adapter->backlight.edpAuxEnCap = auxEnCap;
    adapter->backlight.edpAuxCtrl = ctrl;
    adapter->backlight.edpAuxModeSet = modeSet;
    adapter->backlight.edpAuxMaxVal = maxVal;
    adapter->backlight.lastPercent = curPct;
    *percent = curPct;
    NVRM_LOG("backlight: using eDP DPCD AUX (display=0x%x rev=0x%02x cap=0x%02x/0x%02x/0x%02x 16bit=%u max=%u current=%u%%)",
             display,
             cap[0],
             cap[1],
             cap[2],
             cap[3],
             is16Bit ? 1U : 0U,
             maxVal,
             curPct);
    return true;
}

static bool setEdpAuxBacklight(NVRMOpenAdapter *adapter, uint32_t percent) {
    const NvKmsKapiDisplay display = adapter->backlight.display;
    const bool is16Bit = adapter->backlight.edpAux16Bit;
    const uint32_t maxVal = adapter->backlight.edpAuxMaxVal ? adapter->backlight.edpAuxMaxVal : (is16Bit ? 65535U : 255U);
    uint8_t modeSet = static_cast<uint8_t>((adapter->backlight.edpAuxModeSet & ~0x03U) | 0x02U);
    uint32_t mLen = 1U;
    (void)rmDisplayDpAuxNative(adapter, display, 0x0721U, true, &modeSet, &mLen);

    uint8_t valBuf[2] {};
    uint32_t vLen = is16Bit ? 2U : 1U;
    const uint32_t raw = (percent * maxVal + 50U) / 100U;
    if (is16Bit) {
        valBuf[0] = static_cast<uint8_t>((raw >> 8) & 0xFFU);
        valBuf[1] = static_cast<uint8_t>(raw & 0xFFU);
    } else {
        valBuf[0] = static_cast<uint8_t>(raw & 0xFFU);
    }
    if (rmDisplayDpAuxNative(adapter, display, 0x0722U, true, valBuf, &vLen) != kIOReturnSuccess) {
        return false;
    }
    if (adapter->backlight.edpAuxEnCap) {
        uint8_t ctrl = adapter->backlight.edpAuxCtrl;
        if (percent == 0U) {
            ctrl &= ~0x01U;
        } else {
            ctrl |= 0x01U;
        }
        uint32_t cLen = 1U;
        (void)rmDisplayDpAuxNative(adapter, display, 0x0720U, true, &ctrl, &cLen);
        adapter->backlight.edpAuxCtrl = ctrl;
    }
    adapter->backlight.lastPercent = percent;
    return true;
}

static bool probeAcpiLcdBacklight(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t *percent) {
    if (!adapter->pciDevice) {
        return false;
    }
    IOACPIPlatformDevice *gpuAcpi = findPciAcpiDevice(adapter->pciDevice);
    if (!gpuAcpi) {
        return false;
    }
    IOACPIPlatformDevice *lcdDev = nullptr;
    const IORegistryPlane *acpiPlane = IORegistryEntry::getPlane("IOACPIPlane");
    if (acpiPlane) {
        if (OSIterator *iter = gpuAcpi->getChildIterator(acpiPlane)) {
            while (OSObject *obj = iter->getNextObject()) {
                if (obj->metaCast("IOACPIPlatformDevice")) {
                    auto *child = static_cast<IOACPIPlatformDevice *>(obj);
                    if (child->validateObject("_BCL") == kIOReturnSuccess &&
                        child->validateObject("_BCM") == kIOReturnSuccess) {
                        lcdDev = child;
                        lcdDev->retain();
                        break;
                    }
                }
            }
            iter->release();
        }
    }
    gpuAcpi->release();
    if (!lcdDev) {
        return false;
    }
    OSObject *bclObj = nullptr;
    if (lcdDev->evaluateObject("_BCL", &bclObj) != kIOReturnSuccess || !bclObj) {
        OSSafeReleaseNULL(bclObj);
        lcdDev->release();
        return false;
    }
    auto *arr = OSDynamicCast(OSArray, bclObj);
    uint32_t levels[101] {};
    uint32_t count = 0U;
    if (arr && arr->getCount() > 2U) {
        const unsigned int total = arr->getCount();
        for (unsigned int i = 2U; i < total && count < 101U; ++i) {
            if (auto *num = OSDynamicCast(OSNumber, arr->getObject(i))) {
                levels[count++] = num->unsigned32BitValue();
            }
        }
    }
    bclObj->release();
    if (count < 2U) {
        lcdDev->release();
        return false;
    }
    // Sort ascending so index 0 is minimum and count-1 is maximum.
    for (uint32_t i = 0U; i < count; ++i) {
        for (uint32_t j = i + 1U; j < count; ++j) {
            if (levels[j] < levels[i]) {
                const uint32_t tmp = levels[i];
                levels[i] = levels[j];
                levels[j] = tmp;
            }
        }
    }
    uint32_t curPct = 80U;
    UInt32 bqcVal = 0U;
    if (lcdDev->evaluateInteger("_BQC", &bqcVal) == kIOReturnSuccess) {
        const uint32_t lo = levels[0];
        const uint32_t hi = levels[count - 1U];
        if (hi > lo) {
            const uint32_t clamped = (bqcVal < lo) ? lo : ((bqcVal > hi) ? hi : bqcVal);
            curPct = ((clamped - lo) * 100U + (hi - lo) / 2U) / (hi - lo);
        }
    }
    OSSafeReleaseNULL(adapter->backlight.acpiLcdDev);
    adapter->backlight.acpiLcdDev = lcdDev;
    adapter->backlight.acpiLevelCount = count;
    memcpy(adapter->backlight.acpiLevels, levels, count * sizeof(uint32_t));
    adapter->backlight.backend = kNVRMBacklightAcpiLcd;
    adapter->backlight.display = display;
    adapter->backlight.lastPercent = curPct;
    *percent = curPct;
    NVRM_LOG("backlight: using ACPI %s (_BCL/_BCM levels=%u range=%u..%u current=%u%%)",
             lcdDev->getName() ? lcdDev->getName() : "LCD0",
             count,
             levels[0],
             levels[count - 1U],
             curPct);
    return true;
}

static bool setAcpiLcdBacklight(NVRMOpenAdapter *adapter, uint32_t percent) {
    IOACPIPlatformDevice *lcdDev = adapter->backlight.acpiLcdDev;
    const uint32_t count = adapter->backlight.acpiLevelCount;
    if (!lcdDev || count < 2U) {
        return false;
    }
    const uint32_t lo = adapter->backlight.acpiLevels[0];
    const uint32_t hi = adapter->backlight.acpiLevels[count - 1U];
    const uint32_t target = lo + ((hi - lo) * percent + 50U) / 100U;
    uint32_t best = adapter->backlight.acpiLevels[0];
    uint32_t bestDiff = (target > best) ? (target - best) : (best - target);
    for (uint32_t i = 1U; i < count; ++i) {
        const uint32_t lv = adapter->backlight.acpiLevels[i];
        const uint32_t diff = (target > lv) ? (target - lv) : (lv - target);
        if (diff < bestDiff) {
            best = lv;
            bestDiff = diff;
        }
    }
    OSNumber *arg = OSNumber::withNumber(static_cast<uint64_t>(best), 32);
    if (!arg) {
        return false;
    }
    OSObject *params[1] = {arg};
    const IOReturn rc = lcdDev->evaluateObject("_BCM", nullptr, params, 1);
    arg->release();
    if (rc == kIOReturnSuccess) {
        adapter->backlight.lastPercent = percent;
        return true;
    }
    return false;
}

bool nvkmsProbeBacklight(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t *percent) {
    if (!adapter || !display || !percent) {
        return false;
    }
    bool ownsPanel = false;
    {
        NVScopedLock guard(getNvkmsLock());
        ownsPanel = ownsPanelLocked(adapter, display);
        if (ownsPanel) {
            NvKmsGetDpyAttributeValidValuesParams caps {};
            caps.request.dpyId = nvNvU32ToDpyId(display);
            caps.request.attribute = NV_KMS_DPY_ATTRIBUTE_BACKLIGHT_BRIGHTNESS;
            const auto &values = caps.reply.common;
            int64_t current = 0;
            if (displayIoctlLocked(adapter, NVKMS_IOCTL_GET_DPY_ATTRIBUTE_VALID_VALUES, caps) &&
                values.readable &&
                values.writable &&
                values.type == NV_KMS_ATTRIBUTE_TYPE_RANGE &&
                values.u.range.min == 0 &&
                values.u.range.max == 100 &&
                getDpyAttributeLocked(adapter, display, caps.request.attribute, &current) &&
                current >= 0 &&
                current <= 100) {
                adapter->backlight.backend = kNVRMBacklightNvkms;
                adapter->backlight.display = display;
                adapter->backlight.lastPercent = static_cast<uint32_t>(current);
                *percent = static_cast<uint32_t>(current);
                NVRM_LOG("backlight: using NVKMS backend (display=0x%x current=%u%%)", display, *percent);
                return true;
            }
        }
    }
    if (!ownsPanel) {
        return false;
    }
    if (probeEdpAuxBacklight(adapter, display, percent)) {
        return true;
    }
    if (probeAcpiLcdBacklight(adapter, display, percent)) {
        return true;
    }
    NVRM_LOG("backlight: probe failed on display=0x%x (NVKMS, eDP-AUX, and ACPI _BCL unavailable)", display);
    return false;
}

bool nvkmsSetBacklight(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t percent, bool restore) {
    if (!adapter || percent > 100U) {
        return false;
    }
    const NVRMBacklightBackend backend = adapter->backlight.backend;
    if (backend == kNVRMBacklightEdpAux) {
        if (restore && adapter->backlight.lastPercent == percent) {
            return true;
        }
        return setEdpAuxBacklight(adapter, percent);
    }
    if (backend == kNVRMBacklightAcpiLcd) {
        if (restore && adapter->backlight.lastPercent == percent) {
            return true;
        }
        return setAcpiLcdBacklight(adapter, percent);
    }
    if (backend != kNVRMBacklightNvkms) {
        return false;
    }
    NVScopedLock guard(getNvkmsLock());
    NvKmsSetDpyAttributeParams params {};
    params.request.dpyId = nvNvU32ToDpyId(display);
    params.request.attribute = NV_KMS_DPY_ATTRIBUTE_BACKLIGHT_BRIGHTNESS;
    params.request.value = percent;
    if (!ownsPanelLocked(adapter, display)) {
        return false;
    }
    if (restore) {
        int64_t current = 0;
        if (!getDpyAttributeLocked(adapter, display, params.request.attribute, &current) ||
            current < 0 ||
            current > 100) {
            return false;
        }
        if (current == percent) {
            return true;
        }
    }
    return displayIoctlLocked(adapter, NVKMS_IOCTL_SET_DPY_ATTRIBUTE, params);
}

}

extern "C" {

int nvkms_copyin(void *kptr, NvU64 uaddr, size_t n) {
    if (gCopyinLock != nullptr) {
        const thread_t self = current_thread();
        uintptr_t activeAddr = 0;
        size_t activeSize = 0;
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(gCopyinLock);
        for (uint32_t i = 0; i < kNVRMMaxCopyinSlots; ++i) {
            if (gCopyinSlots[i].thread == self) {
                activeAddr = gCopyinSlots[i].addr;
                activeSize = gCopyinSlots[i].size;
                break;
            }
        }
        IOSimpleLockUnlockEnableInterrupt(gCopyinLock, s);
        if (activeAddr != 0 && static_cast<uintptr_t>(uaddr) == activeAddr && n == activeSize) {
            memcpy(kptr, reinterpret_cast<const void *>(activeAddr), n);
            return 0;
        }
    }
    return copyin(static_cast<user_addr_t>(uaddr), kptr, n);
}

int nvkms_copyout(NvU64 uaddr, const void *kptr, size_t n) { return copyout(kptr, static_cast<user_addr_t>(uaddr), n); }

void nvkms_yield(void) { os_schedule(); }

void nvkms_dump_stack(void) { os_dump_stack(); }

NvBool nvkms_syncpt_op(enum NvKmsSyncPtOp op, NvKmsSyncPtOpParams *params) {
    (void)op;
    (void)params;
    return NV_FALSE;
}

int nvkms_snprintf(char *str, size_t size, const char *format, ...) {
    va_list ap;
    va_start(ap, format);
    const int n = vsnprintf(str, size, format, ap);
    va_end(ap);
    return n;
}

int nvkms_vsnprintf(char *str, size_t size, const char *format, va_list ap) { return vsnprintf(str, size, format, ap); }

void nvkms_log(const int level, const char *gpuPrefix, const char *msg) {
    if (level == NVKMS_LOG_LEVEL_ERROR) {
        IOLog("NVRMOpen [NVKMS ERR]%s%s\n", gpuPrefix != nullptr ? gpuPrefix : " ", msg != nullptr ? msg : "");
        return;
    }
#ifdef DEBUG
    if (NVRMOpenRegistry::gDebugLogging) {
        const char *tag = (level == NVKMS_LOG_LEVEL_WARN) ? "WARN" : "INFO";
        IOLog("NVRMOpen [NVKMS %s]%s%s\n", tag, gpuPrefix != nullptr ? gpuPrefix : " ", msg != nullptr ? msg : "");
    }
#endif
}

struct nvkms_ref_ptr *nvkms_alloc_ref_ptr(void *ptr) {
    auto *rp = static_cast<nvkms_ref_ptr *>(IOMalloc(sizeof(nvkms_ref_ptr)));
    if (rp == nullptr) {
        return nullptr;
    }
    __atomic_store_n(&rp->ptr, ptr, __ATOMIC_RELEASE);
    __atomic_store_n(&rp->refCount, 1, __ATOMIC_RELEASE);
    return rp;
}

void nvkms_free_ref_ptr(struct nvkms_ref_ptr *ref_ptr) {
    if (ref_ptr == nullptr) {
        return;
    }
    __atomic_store_n(&ref_ptr->ptr, nullptr, __ATOMIC_RELEASE);
    (void)nvkms_dec_ref(ref_ptr);
}

void nvkms_inc_ref(struct nvkms_ref_ptr *ref_ptr) {
    if (ref_ptr == nullptr) {
        return;
    }
    // Called from primary hard ISR (non-stall / VBlank / completion callbacks); must remain lock-free.
    __atomic_fetch_add(&ref_ptr->refCount, 1, __ATOMIC_RELAXED);
}

void *nvkms_dec_ref(struct nvkms_ref_ptr *ref_ptr) {
    if (ref_ptr == nullptr) {
        return nullptr;
    }
    void *ptr = __atomic_load_n(&ref_ptr->ptr, __ATOMIC_ACQUIRE);
    if (__atomic_sub_fetch(&ref_ptr->refCount, 1, __ATOMIC_ACQ_REL) <= 0) {
        IOFree(ref_ptr, sizeof(nvkms_ref_ptr));
    }
    return ptr;
}

static nvkms_timer_handle_t *allocNvkmsTimerCommon(
    nvkms_timer_proc_t *proc, void *dataPtr, struct nvkms_ref_ptr *refPtr, NvU32 dataU32, NvU64 usec, bool selfFree) {
    auto *timer = static_cast<nvkms_timer_t *>(IOMallocZero(sizeof(nvkms_timer_t)));
    if (timer == nullptr) {
        return nullptr;
    }
    timer->stateLock = IOSimpleLockAlloc();
    timer->proc = proc;
    timer->dataPtr = dataPtr;
    timer->refPtr = refPtr;
    timer->dataU32 = dataU32;
    timer->selfFree = selfFree;
    timer->call = thread_call_allocate(nvkmsTimerTrampoline, timer);
    if (timer->stateLock == nullptr || timer->call == nullptr) {
        nvkmsDestroyTimerObj(timer);
        return nullptr;
    }

    if (usec == 0) {
        thread_call_enter(timer->call);
    } else {
        uint64_t now = 0;
        uint64_t deltaAbs = 0;
        clock_get_uptime(&now);
        nanoseconds_to_absolutetime(usec * 1000ULL, &deltaAbs);
        thread_call_enter_delayed(timer->call, now + deltaAbs);
    }
    return timer;
}

nvkms_timer_handle_t *nvkms_alloc_timer(nvkms_timer_proc_t *proc, void *dataPtr, NvU32 dataU32, NvU64 usec) {
    return allocNvkmsTimerCommon(proc, dataPtr, nullptr, dataU32, usec, false);
}

NvBool nvkms_alloc_timer_with_ref_ptr(nvkms_timer_proc_t *proc,
                                      struct nvkms_ref_ptr *ref_ptr,
                                      NvU32 dataU32,
                                      NvU64 usec) {
    // Invoked from primary hard ISR; enqueue into preallocated ring without heap or lock allocation.
    if (proc == nullptr || gDeferredLock == nullptr || gDeferredCall == nullptr) {
        return NV_FALSE;
    }

    bool needKick = false;
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(gDeferredLock);
    if (gDeferredClosing) {
        IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);
        return NV_FALSE;
    }
    const uint64_t epoch = __atomic_load_n(&gDeferredEpoch, __ATOMIC_ACQUIRE);
    if (gDeferredCount >= kNVKMSDeferredQueueCap) {
        IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);
        return NV_FALSE;
    }
    if (ref_ptr != nullptr) {
        nvkms_inc_ref(ref_ptr);
    }
    NVKMSDeferredTimerItem &slot = gDeferredRing[gDeferredTail];
    slot.epoch = epoch;
    slot.proc = proc;
    slot.refPtr = ref_ptr;
    slot.dataU32 = dataU32;
    slot.usec = usec;
    gDeferredTail = (gDeferredTail + 1U) % kNVKMSDeferredQueueCap;
    gDeferredCount++;
    if (!gDeferredDraining) {
        gDeferredDraining = true;
        needKick = true;
    }
    IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);

    if (needKick) {
        thread_call_enter(gDeferredCall);
    }
    return NV_TRUE;
}

void nvkms_free_timer(nvkms_timer_handle_t *handle) {
    if (handle == nullptr || handle->stateLock == nullptr) {
        return;
    }

    // Cancel before transferring free ownership so the trampoline cannot free handle concurrently.
    const IOInterruptState s0 = IOSimpleLockLockDisableInterrupt(handle->stateLock);
    handle->canceled = true;
    IOSimpleLockUnlockEnableInterrupt(handle->stateLock, s0);

    const boolean_t canceledPending = (handle->call != nullptr) ? thread_call_cancel(handle->call) : TRUE;

    const IOInterruptState s1 = IOSimpleLockLockDisableInterrupt(handle->stateLock);
    const bool freeNow = (canceledPending != FALSE) || handle->complete;
    if (!freeNow) {
        handle->ownerFreed = true;
    }
    IOSimpleLockUnlockEnableInterrupt(handle->stateLock, s1);

    if (freeNow) {
        nvkmsDestroyTimerObj(handle);
    }
}

void nvkms_event_queue_changed(nvkms_per_open_handle_t *pOpenKernel, NvBool eventsAvailable) {
    // Dispatch asynchronously so KAPI event drain does not re-enter kmsLock from inside nvKmsIoctl().
    if (pOpenKernel == nullptr ||
        !eventsAvailable ||
        pOpenKernel->eventLock == nullptr ||
        pOpenKernel->eventCall == nullptr) {
        return;
    }
    bool needKick = false;
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(pOpenKernel->eventLock);
    if (!pOpenKernel->closing) {
        pOpenKernel->flips.noteQueued(gDispatchEpoch);
        pOpenKernel->eventPending = true;
        if (!pOpenKernel->eventRunning) {
            pOpenKernel->eventRunning = true;
            needKick = true;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(pOpenKernel->eventLock, s);
    if (needKick) {
        thread_call_enter(pOpenKernel->eventCall);
    }
}

void *nvkms_get_per_open_data(int fd) {
    (void)fd;
    return nullptr;
}

NvBool nvkms_open_gpu(NvU32 gpuId, NvBool reset_aware) {
    (void)reset_aware;
    NVRMOpenAdapter *adapter = NVRMOpenRegistry::findByGpuId(gpuId);
    if (adapter == nullptr) {
        return NV_FALSE;
    }
    __atomic_fetch_add(&adapter->openRefCount, 1U, __ATOMIC_ACQ_REL);
    return NV_TRUE;
}

void nvkms_close_gpu(NvU32 gpuId, NvBool reset_aware) {
    (void)reset_aware;
    NVRMOpenAdapter *adapter = NVRMOpenRegistry::findByGpuId(gpuId);
    if (adapter == nullptr) {
        return;
    }
    uint32_t cur = __atomic_load_n(&adapter->openRefCount, __ATOMIC_ACQUIRE);
    while (cur > 0U) {
        if (__atomic_compare_exchange_n(
                &adapter->openRefCount, &cur, cur - 1U, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            break;
        }
    }
}

NvU32 nvkms_enumerate_gpus(nv_gpu_info_t *gpu_info) {
    return NVRMOpenRegistry::enumerateAdapters(gpu_info, kNVRMMaxAdapters);
}

NvBool nvkms_allow_write_combining(void) { return NV_TRUE; }
NvBool nvkms_kernel_supports_syncpts(void) { return NV_FALSE; }
NvBool nvkms_fd_is_nvidia_chardev(int fd) {
    (void)fd;
    return NV_FALSE;
}

struct nvkms_per_open *nvkms_open_from_kapi(struct NvKmsKapiDevice *device) {
    IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
    if (kmsLock == nullptr) {
        return nullptr;
    }
    auto *popen = static_cast<nvkms_per_open *>(IOMallocZero(sizeof(nvkms_per_open)));
    if (popen == nullptr) {
        return nullptr;
    }
    popen->kapiDevice = device;
    for (auto &head : popen->primaryHwHead) {
        head = NV_INVALID_HEAD;
    }
    popen->eventLock = IOSimpleLockAlloc();
    popen->eventCall = thread_call_allocate(nvkmsEventQueueWorker, popen);
    if (popen->eventLock == nullptr || popen->eventCall == nullptr) {
        if (popen->eventCall != nullptr) {
            thread_call_free(popen->eventCall);
        }
        if (popen->eventLock != nullptr) {
            IOSimpleLockFree(popen->eventLock);
        }
        IOFree(popen, sizeof(nvkms_per_open));
        return nullptr;
    }
    IOLockLock(kmsLock);
    popen->nvkmsData = nvKmsOpen(0, NVKMS_CLIENT_KERNEL_SPACE, popen);
    if (popen->nvkmsData) {
        popen->next = gKapiOpens;
        gKapiOpens = popen;
    }
    IOLockUnlock(kmsLock);
    if (popen->nvkmsData == nullptr) {
        thread_call_free(popen->eventCall);
        IOSimpleLockFree(popen->eventLock);
        IOFree(popen, sizeof(nvkms_per_open));
        return nullptr;
    }
    return popen;
}

void nvkms_close_from_kapi(struct nvkms_per_open *popen) {
    if (popen == nullptr) {
        return;
    }
    NVRMOpenRegistry::stopNvkmsEvents(popen->kapiDevice);
    {
        NVScopedLock guard(NVRMOpenRegistry::getNvkmsLock());
        for (auto **it = &gKapiOpens; *it; it = &(*it)->next) {
            if (*it == popen) {
                *it = popen->next;
                break;
            }
        }
        nvKmsClose(popen->nvkmsData);
    }
    thread_call_free(popen->eventCall);
    IOSimpleLockFree(popen->eventLock);
    IOFree(popen, sizeof(nvkms_per_open));
}

static void recordNvkmsHeadRouting(nvkms_per_open *popen, const NvKmsSetModeParams &params) {
    if (!params.request.commit ||
        params.reply.status != NVKMS_SET_MODE_STATUS_SUCCESS ||
        !(params.request.requestedDispsBitMask & 1U)) {
        return;
    }
    // KAPI addresses the first display engine. Only requested heads have a valid reply.
    const uint32_t mask = params.request.disp[0].requestedHeadsBitMask;
    for (uint32_t i = 0; i < NVKMS_KAPI_MAX_HEADS; ++i) {
        const auto &head = params.reply.disp[0].head[i];
        if ((mask & (1U << i)) && head.status == NVKMS_SET_MODE_ONE_HEAD_STATUS_SUCCESS) {
            popen->primaryHwHead[i] = head.hwHead;
        }
    }
}

NvBool nvkms_ioctl_from_kapi(struct nvkms_per_open *popen, NvU32 cmd, void *params_address, const size_t params_size) {
    IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
    if (popen == nullptr || kmsLock == nullptr) {
        return NV_FALSE;
    }
    IOLockLock(kmsLock);
    const NvBool ok = (popen->nvkmsData != nullptr)
                          ? nvKmsIoctl(popen->nvkmsData, cmd, reinterpret_cast<NvU64>(params_address), params_size)
                          : NV_FALSE;
    if (ok && cmd == NVKMS_IOCTL_SET_MODE && params_size == sizeof(NvKmsSetModeParams)) {
        recordNvkmsHeadRouting(popen, *static_cast<const NvKmsSetModeParams *>(params_address));
    }
    if (ok &&
        cmd == NVKMS_IOCTL_GET_NEXT_EVENT &&
        params_size == sizeof(NvKmsGetNextEventParams) &&
        static_cast<NvKmsGetNextEventParams *>(params_address)->reply.valid) {
        ++popen->flips.dequeued;
    }
    IOLockUnlock(kmsLock);
    return ok;
}

NvBool nvkms_ioctl_from_kapi_try_pmlock(struct nvkms_per_open *popen,
                                        NvU32 cmd,
                                        void *params_address,
                                        const size_t params_size) {
    return nvkms_ioctl_from_kapi(popen, cmd, params_address, params_size);
}

nvkms_sema_handle_t *nvkms_sema_alloc(void) {
    auto *s = static_cast<nvkms_sema_t *>(IOMalloc(sizeof(nvkms_sema_t)));
    if (s == nullptr) {
        return nullptr;
    }
    s->lock = IOLockAlloc();
    if (s->lock == nullptr) {
        IOFree(s, sizeof(nvkms_sema_t));
        return nullptr;
    }
    s->count = 1;
    return s;
}

void nvkms_sema_free(nvkms_sema_handle_t *sema) {
    if (sema == nullptr) {
        return;
    }
    if (sema->lock != nullptr) {
        IOLockFree(sema->lock);
    }
    IOFree(sema, sizeof(nvkms_sema_t));
}

void nvkms_sema_down(nvkms_sema_handle_t *sema) {
    if (sema == nullptr || sema->lock == nullptr) {
        return;
    }
    IOLockLock(sema->lock);
    while (sema->count <= 0) {
        IOLockSleep(sema->lock, &sema->count, THREAD_UNINT);
    }
    sema->count--;
    IOLockUnlock(sema->lock);
}

void nvkms_sema_up(nvkms_sema_handle_t *sema) {
    if (sema == nullptr || sema->lock == nullptr) {
        return;
    }
    IOLockLock(sema->lock);
    sema->count++;
    IOLockWakeup(sema->lock, &sema->count, true);
    IOLockUnlock(sema->lock);
}

struct nvkms_backlight_device *nvkms_register_backlight(NvU32 gpu_id,
                                                        NvU32 display_id,
                                                        void *drv_priv,
                                                        NvU32 current_brightness) {
    (void)gpu_id;
    (void)display_id;
    (void)drv_priv;
    (void)current_brightness;
    return nullptr;
}

void nvkms_unregister_backlight(struct nvkms_backlight_device *nvkms_bd) { (void)nvkms_bd; }
}
