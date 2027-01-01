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
#include <IOKit/graphics/IOGraphicsTypes.h>
#include <IOKit/IOLocks.h>
#include <IOKit/acpi/IOACPIPlatformDevice.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSNumber.h>
#include <kern/clock.h>
#include <kern/thread.h>
#include <kern/thread_call.h>
#include <kern/sched_prim.h>
#include <sys/queue.h>

#include "NVRMOpen/NVRMOpenInternal.hpp"

extern "C" {
#include <os/nv_memory_type.h>
// os-interface.h and the RM API pull in distinct copies of rs_access.h.
NV_STATUS NV_API_CALL os_delay_us(NvU32);
NvBool NV_API_CALL os_semaphore_may_sleep(void);
NV_STATUS NV_API_CALL os_schedule(void);
#include <nvidia-modeset-os-interface.h>
#include <nv-modeset-interface.h>
#include <nv-kernel-rmapi-ops.h>
#include <ctrl/ctrl0073/ctrl0073system.h>
#include <nvmisc.h>
#include <displayport/dpcd.h>
#include <../modeset/timing/nvtiming.h>
#include <nvkms-modetimings.h>
void NVT_TIMINGtoNvModeTimings(const NVT_TIMING *, NvModeTimingsPtr);
nvkms_timer_proc_t nvKmsServiceNonStallInterrupt;
nvkms_timer_proc_t nvHandleHotplugEventDeferredWork;
}

struct nvkms_timer_t {
    thread_call_t call;
    nvkms_timer_proc_t *proc;
    void *dataPtr;
    NvU32 dataU32;
    bool canceled;
    bool complete;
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

struct NVOutputMode {
    NvModeTimings timing;
    uint8_t ctaVic;
    bool standard;
    bool preferRgb;
    bool needs420;
    bool limited;
};

struct NVOutputQuery {
    NvKmsDpyOutputColorFormatInfo formats;
    uint32_t maxPixelClockKHz;
    bool supportsHDR;
    NvKmsDeviceHandle device;
    NvKmsDispHandle disp;
};

struct NVOutputState {
    NVOutputQuery query;
    bool preferCta;
    bool cacheable;
    NVOutputMode *modes;
    uint32_t count;
    bool validated420;

    void clear() {
        if (modes) {
            IOFree(modes, count * sizeof(*modes));
        }
        *this = NVOutputState {};
    }
    const NVOutputMode *find(NvModeTimings wire) const {
        const bool ctaFirst = preferCta || wire.hdmi3D;
        nvKmsUpdateNvModeTimingsForHdmi3D(&wire, NV_FALSE);
        const NVOutputMode *best = nullptr;
        for (uint32_t i = 0; i < count; ++i) {
            const auto &mode = modes[i];
            if (!NvModeTimingsMatch(&mode.timing, &wire, NV_TRUE, NV_TRUE)) {
                continue;
            }
            if (!best ||
                (ctaFirst && mode.standard != best->standard ? mode.standard : best->needs420 && !mode.needs420)) {
                best = &mode;
            }
        }
        return best;
    }
};

struct NVOutputProfile {
    NVOutputQuery probe;
    NVOutputState active;
    NVOutputState pending;

    NVOutputState &enumerating() { return pending.query.device ? pending : active; }
    const NVOutputState &enumerating() const { return pending.query.device ? pending : active; }

    void clear() {
        pending.clear();
        active.clear();
    }
};

// Only consecutive KAPI timing checks can share an answer. Modesets always validate against current limits.
struct NVModePreflight {
    static constexpr uint32_t kCapacity = 64;
    static constexpr uint64_t kMaxBatchUsec = 500000;
    NvKmsValidateModeParams entries[kCapacity];
    NvKmsValidateModeParams scratch;
    uint64_t started;
    uint32_t count;
    uint32_t next;
#ifdef DEBUG
    char infoString[256];
    uint32_t hits;
    uint32_t checks;
    uint64_t elapsed;
#endif

    void invalidate() { count = 0; }

    template <typename Submit>
    NvBool validate(NvKmsValidateModeParams &params, bool reusable, Submit submit, const bool *yuv420 = nullptr) {
        // The validation ioctl reports packing in its reply only.
        const auto matches = [&](const NvKmsValidateModeReply &reply) {
            return !yuv420 || (reply.valid && (reply.yuv420Mode != NV_YUV420_MODE_NONE) == *yuv420);
        };
        const auto now = nvkms_get_usec();
        if (reusable) {
            if (count && now - started >= kMaxBatchUsec) {
                invalidate();
            }
            // KAPI zero-initializes the request, including the sink, validation overrides and output policy.
            for (uint32_t i = 0; i < count; ++i) {
                if (!memcmp(&entries[i].request, &params.request, sizeof(params.request)) &&
                    matches(entries[i].reply)) {
                    params.reply = entries[i].reply;
#ifdef DEBUG
                    ++hits;
#endif
                    return NV_TRUE;
                }
            }
        }
        const NvBool ok = submit() && matches(params.reply);
#ifdef DEBUG
        ++checks;
        elapsed += nvkms_get_usec() - now;
#endif
        if (reusable && ok && params.reply.valid) {
            if (!count) {
                started = now;
                next = 0;
            }
            entries[next] = params;
            next = (next + 1U) % kCapacity;
            if (count < kCapacity) {
                ++count;
            }
        }
        return ok;
    }

#ifdef DEBUG
    void flushStats() {
        if (checks || hits) {
            NVRM_DBG("Timing preflight: reused=%u validated=%u validation_us=%llu", hits, checks, elapsed);
            hits = checks = 0;
            elapsed = 0;
        }
    }
#endif

    void finish() {
        invalidate();
#ifdef DEBUG
        flushStats();
#endif
    }
};

struct nvkms_per_open {
    nvkms_per_open *next;
    NVKMSFlipQueue flips;
    NVModePreflight preflight;
    struct {
        uint32_t heads;
        bool limited;
        NVRMDisplayViewport viewport;
    } modeset;
    NVOutputProfile outputs[NV_DPY_ID_MAX_DPYS_IN_LIST];
    NVOutputProfile *output(NvU32 display) {
        return display && !(display & (display - 1U)) ? &outputs[__builtin_ctz(display)] : nullptr;
    }
    uint32_t bootDisplays;
    uint32_t primaryHwHead[NVKMS_KAPI_MAX_HEADS];
    bool supportsFlipSynchronizedInfoframes;
    void *nvkmsData;
    struct NvKmsKapiDevice *kapiDevice;
    IOSimpleLock *eventLock;
    thread_call_t eventCall;
    bool eventPending;
    bool eventRunning;
    bool eventPaused;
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
        if (popen->eventPaused || !popen->eventPending || !popen->kapiDevice) {
            popen->eventRunning = false;
            const bool wake = popen->eventPaused;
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
    NVScopedLock guard(NVRMOpenRegistry::getNvkmsLock());
    if (NVRMOpenRegistry::waitForNvkmsResume(&timer->canceled) && timer->proc) {
        timer->proc(timer->dataPtr, timer->dataU32);
    }
    // The callback can cancel its own timer while holding the modeset lock.
    if (timer->canceled) {
        nvkmsDestroyTimerObj(timer);
    } else {
        timer->complete = true;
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
        const auto &op = *static_cast<const nvidia_kernel_rmapi_ops_t *>(ops);
        if (op.op == NV04_CONTROL &&
            op.params.control.cmd == NV0073_CTRL_CMD_SYSTEM_GET_HOTPLUG_UNPLUG_STATE &&
            op.params.control.status != NV_OK) {
            // This read consumes the HPD masks. Report the original status without issuing another control.
            static uint32_t failures;
            const auto n = __atomic_add_fetch(&failures, 1U, __ATOMIC_RELAXED);
            if (!(n & (n - 1U)))
                NVRM_LOG("RM hotplug mask query failed: 0x%x (%u failures)", op.params.control.status, n);
        }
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

struct NVKMSDeferredNode {
    NVKMSDeferredTimerItem item;
    STAILQ_ENTRY(NVKMSDeferredNode) link;
};

struct nvkms_ref_ptr {
    void *ptr;
    int32_t refCount;
    // Device references own non-stall work and display references own overflow hotplug work.
    NVKMSDeferredNode pending;
};

STAILQ_HEAD(NVKMSDeferredQueue, NVKMSDeferredNode);
static constexpr uint32_t kNVKMSDeferredQueueCap = 512U;
static IOSimpleLock *gDeferredLock = nullptr;
static IOWorkLoop *gDeferredLoop = nullptr;
static IOInterruptEventSource *gDeferredInterrupt = nullptr;
static IOTimerEventSource *gDeferredTimer = nullptr;
static NVKMSDeferredQueue gDeferredQueue STAILQ_HEAD_INITIALIZER(gDeferredQueue);
static NVKMSDeferredNode gDeferredRing[kNVKMSDeferredQueueCap] {};
static uint32_t gDeferredTail = 0;
static uint64_t gDeferredDrops = 0;
static uint64_t gHotplugDrops = 0;
static bool gDeferredDraining = false;
// Pin the queue before taking its interrupt lock, which shutdown also frees.
static constexpr uint32_t kDeferredClosed = 1U << 31;
static uint32_t gDeferredUsers = kDeferredClosed;

static uint64_t timerDeadline(NvU64 usec) {
    uint64_t now = 0;
    uint64_t delta = 0;
    clock_get_uptime(&now);
    if (usec > UINT64_MAX / NSEC_PER_USEC) {
        return UINT64_MAX;
    }
    nanoseconds_to_absolutetime(usec * NSEC_PER_USEC, &delta);
    return delta > UINT64_MAX - now ? UINT64_MAX : now + delta;
}

static void dispatchTimer(const NVKMSDeferredTimerItem &item, bool cancel) {
    NVScopedLock guard(NVRMOpenRegistry::getNvkmsLock());
    const bool run = !cancel &&
                     !(__atomic_load_n(&gDeferredUsers, __ATOMIC_ACQUIRE) & kDeferredClosed) &&
                     NVRMOpenRegistry::waitForNvkmsResume(nullptr);
    void *data = item.refPtr ? nvkms_dec_ref(item.refPtr) : nullptr;
    if (run && (!item.refPtr || data)) {
        gDispatchEpoch = item.epoch;
        item.proc(data, item.dataU32);
        gDispatchEpoch = 0;
    }
}

// The interrupt and timer actions share one work loop gate.
struct NVKMSDelayedTimer {
    NVKMSDeferredTimerItem item;
    uint64_t deadline;
    NVKMSDelayedTimer *next;
};
static NVKMSDelayedTimer *gDelayedTimers = nullptr;

static void drainDelayedTimers(bool cancel) {
    while (gDelayedTimers) {
        auto *timer = gDelayedTimers;
        if (!cancel) {
            uint64_t now = 0;
            clock_get_uptime(&now);
            if (timer->deadline > now) {
                gDeferredTimer->wakeAtTime(timer->deadline);
                return;
            }
        }
        gDelayedTimers = timer->next;
        dispatchTimer(timer->item, cancel);
        IOFree(timer, sizeof(*timer));
    }
}

static void nvkmsDeferredTimerWorker(OSObject *, IOInterruptEventSource *, int) {
    static uint64_t reportedDrops = 0;
    static uint64_t nextReportNs = 0;
    for (;;) {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(gDeferredLock);
        auto *node = STAILQ_FIRST(&gDeferredQueue);
        if (!node) {
            gDeferredDraining = false;
            const bool closing = __atomic_load_n(&gDeferredUsers, __ATOMIC_RELAXED) & kDeferredClosed;
            IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);
            if (closing) {
                thread_wakeup(&gDeferredUsers);
            }
            return;
        }
        STAILQ_REMOVE_HEAD(&gDeferredQueue, link);
        const auto item = node->item;
        // An interrupt during dispatch must schedule another pass, even on the same reference.
        node->item = NVKMSDeferredTimerItem {};
        const uint64_t drops = gDeferredDrops;
        const uint64_t hotplugDrops = gHotplugDrops;
        IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);

        if (drops != reportedDrops) {
            const uint64_t now = os_get_monotonic_time_ns();
            if (now >= nextReportNs) {
                NVRM_LOG("NVKMS deferred queue full, dropped %llu callbacks (%llu hotplug)", drops, hotplugDrops);
                reportedDrops = drops;
                nextReportNs = now + NSEC_PER_SEC;
            }
        }

        if (!item.usec) {
            dispatchTimer(item, false);
            continue;
        }
        auto *timer = static_cast<NVKMSDelayedTimer *>(IOMalloc(sizeof(NVKMSDelayedTimer)));
        if (!timer) {
            dispatchTimer(item, true);
            continue;
        }
        timer->item = item;
        timer->deadline = timerDeadline(item.usec);
        auto **link = &gDelayedTimers;
        while (*link && (*link)->deadline <= timer->deadline) {
            link = &(*link)->next;
        }
        timer->next = *link;
        *link = timer;
        if (timer == gDelayedTimers) {
            gDeferredTimer->wakeAtTime(timer->deadline);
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

void finishNvkmsPreflight(NvKmsKapiDevice *device) {
    NVScopedLock guard(getNvkmsLock());
    if (auto *open = findKapiOpenLocked(device)) {
        open->preflight.finish();
    }
}

#ifdef DEBUG
void flushNvkmsPreflightStats(NvKmsKapiDevice *device) {
    NVScopedLock guard(getNvkmsLock());
    if (auto *open = findKapiOpenLocked(device)) {
        open->preflight.flushStats();
    }
}
#endif

uint32_t getNvkmsBootDisplays(struct NvKmsKapiDevice *device) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    return open && !open->closing ? open->bootDisplays : 0U;
}

bool nvkmsSupportsFlipSynchronizedInfoframes(struct NvKmsKapiDevice *device) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    return open && !open->closing && open->supportsFlipSynchronizedInfoframes;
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

void stopNvkmsEvents(struct NvKmsKapiDevice *device, bool closing) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    if (!open) {
        return;
    }
    IOInterruptState state = IOSimpleLockLockDisableInterrupt(open->eventLock);
    open->eventPaused = true;
    open->closing |= closing;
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

void resumeNvkmsEvents(NvKmsKapiDevice *device) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    if (!open || open->closing) {
        return;
    }
    const auto state = IOSimpleLockLockDisableInterrupt(open->eventLock);
    open->eventPaused = false;
    const bool kick = open->eventPending && !open->eventRunning;
    if (kick) {
        open->eventRunning = true;
    }
    IOSimpleLockUnlockEnableInterrupt(open->eventLock, state);
    if (kick) {
        thread_call_enter(open->eventCall);
    }
}

void detachSuspendedNvkmsDevice(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev) {
    // Drop the query reference first so closing the owner destroys EVO without restoring the console.
    nvkmsFreeQueryClient(adapter);
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(dev);
    guard.unlock();
    nvkms_close_from_kapi(open);
    const auto state = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    adapter->nvkmsKapiDevice = nullptr;
    adapter->nvkmsOwnerHeld = false;
    IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, state);
}

bool startNvkmsDispatch() {
    gCopyinLock = IOSimpleLockAlloc();
    gDeferredLock = IOSimpleLockAlloc();
    gDeferredLoop = IOWorkLoop::workLoop();
    if (gCopyinLock && gDeferredLock && gDeferredLoop) {
        gDeferredInterrupt = IOInterruptEventSource::interruptEventSource(gDeferredLoop, nvkmsDeferredTimerWorker);
        gDeferredTimer =
            IOTimerEventSource::timerEventSource(kIOTimerEventSourceOptionsPriorityWorkLoop,
                                                 gDeferredLoop,
                                                 [](OSObject *, IOTimerEventSource *) { drainDelayedTimers(false); });
        if (gDeferredInterrupt &&
            gDeferredTimer &&
            gDeferredLoop->addEventSource(gDeferredInterrupt) == kIOReturnSuccess &&
            gDeferredLoop->addEventSource(gDeferredTimer) == kIOReturnSuccess) {
            __atomic_store_n(&gDeferredUsers, 0U, __ATOMIC_RELEASE);
            return true;
        }
    }
    stopNvkmsDispatch();
    return false;
}

void stopNvkmsDispatch() {
    if (gDeferredLock) {
        auto state = IOSimpleLockLockDisableInterrupt(gDeferredLock);
        __atomic_fetch_or(&gDeferredUsers, kDeferredClosed, __ATOMIC_ACQ_REL);
        // Let the worker drain accepted entries, including their NVKMS references.
        while (gDeferredDraining || __atomic_load_n(&gDeferredUsers, __ATOMIC_ACQUIRE) != kDeferredClosed) {
            assert_wait(&gDeferredUsers, THREAD_UNINT);
            IOSimpleLockUnlockEnableInterrupt(gDeferredLock, state);
            thread_block(THREAD_CONTINUE_NULL);
            state = IOSimpleLockLockDisableInterrupt(gDeferredLock);
        }
        IOSimpleLockUnlockEnableInterrupt(gDeferredLock, state);
    }
    // Removal takes the work loop gate, joining even an action past its last queue unlock.
    if (gDeferredInterrupt) {
        gDeferredLoop->removeEventSource(gDeferredInterrupt);
        OSSafeReleaseNULL(gDeferredInterrupt);
    }
    if (gDeferredTimer) {
        gDeferredLoop->removeEventSource(gDeferredTimer);
        OSSafeReleaseNULL(gDeferredTimer);
    }
    OSSafeReleaseNULL(gDeferredLoop);
    drainDelayedTimers(true);
    if (gDeferredLock) {
        IOSimpleLockFree(gDeferredLock);
        gDeferredLock = nullptr;
    }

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
    if (adapter == nullptr || !__atomic_load_n(&adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE)) {
        return false;
    }
    IOLock *kmsLock = getNvkmsLock();
    if (kmsLock == nullptr) {
        return false;
    }
    auto *allocParams =
        static_cast<struct NvKmsAllocDeviceParams *>(IOMallocZero(sizeof(struct NvKmsAllocDeviceParams)));
    if (allocParams == nullptr) {
        return false;
    }

    const char *verStr = adapter->nvkmsKapiTable.versionString;
    if (verStr != nullptr) {
        strlcpy(allocParams->request.versionString, verStr, sizeof(allocParams->request.versionString));
    }
    allocParams->request.deviceId.rmDeviceId = adapter->rmDeviceInstance;
    allocParams->request.no3d = NV_TRUE;
    allocParams->request.enableConsoleHotplugHandling = NV_FALSE;

    NVScopedLock guard(kmsLock);
    // Query clients never subscribe to events.
    void *data = adapter->nvkmsQueryData ? nullptr : nvKmsOpen(0, NVKMS_CLIENT_KERNEL_SPACE, nullptr);
    const bool ok =
        data &&
        nvKmsIoctl(data, NVKMS_IOCTL_ALLOC_DEVICE, reinterpret_cast<NvU64>(allocParams), sizeof(*allocParams)) &&
        allocParams->reply.status == NVKMS_ALLOC_DEVICE_STATUS_SUCCESS &&
        allocParams->reply.numDisps;
    if (ok) {
        adapter->displayIsGpuL2Coherent = allocParams->reply.displayIsGpuL2Coherent != NV_FALSE;
        adapter->nvkmsQueryData = data;
        adapter->nvkmsQueryDevHandle = allocParams->reply.deviceHandle;
        adapter->nvkmsQueryDispHandle = allocParams->reply.dispHandles[0];
    } else if (data) {
        nvKmsClose(data);
    }
    guard.unlock();
    IOFree(allocParams, sizeof(*allocParams));
    return ok;
}

void nvkmsFreeQueryClient(NVRMOpenAdapter *adapter) {
    NVScopedLock guard(getNvkmsLock());
    if (!adapter || !adapter->nvkmsQueryData) {
        return;
    }
    if (adapter->nvkmsQueryDevHandle && !adapter->nv.is_shutdown) {
        NvKmsFreeDeviceParams params {};
        params.request.deviceHandle = adapter->nvkmsQueryDevHandle;
        (void)nvKmsIoctl(
            adapter->nvkmsQueryData, NVKMS_IOCTL_FREE_DEVICE, reinterpret_cast<NvU64>(&params), sizeof(params));
    }
    nvKmsClose(adapter->nvkmsQueryData);
    adapter->nvkmsQueryData = nullptr;
    adapter->nvkmsQueryDevHandle = 0;
    adapter->nvkmsQueryDispHandle = 0;
}

template <typename Params> static bool displayIoctlLocked(NVRMOpenAdapter *adapter, NvU32 cmd, Params &params) {
    if (!adapter->nvkmsQueryData ||
        !adapter->nvkmsQueryDevHandle ||
        !adapter->nvkmsQueryDispHandle ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return false;
    }
    params.request.deviceHandle = adapter->nvkmsQueryDevHandle;
    params.request.dispHandle = adapter->nvkmsQueryDispHandle;
    return nvKmsIoctl(adapter->nvkmsQueryData, cmd, reinterpret_cast<NvU64>(&params), sizeof(params));
}

static constexpr uint32_t kDeepColor = kIOBitsPerColorComponent10 | kIOBitsPerColorComponent12;

static uint32_t depthBits(uint32_t minimum, uint32_t maximum) {
    uint32_t bits = 0;
    for (uint32_t bpc = 6; bpc <= 12; bpc += 2) {
        if (minimum && bpc >= minimum && bpc <= maximum) {
            bits |= 1U << ((bpc - 6) / 2);
        }
    }
    return bits;
}

static bool hasAudio(const NVT_EDID_CEA861_INFO &cea) {
    if (cea.basic_caps & NVT_CEA861_CAP_BASIC_AUDIO) {
        return true;
    }
    for (const auto &sad : cea.audio) {
        if (sad.byte1 && (sad.byte2 & NVT_CEA861_AUDIO_SAMPLE_RATE_MASK)) {
            return true;
        }
    }
    return false;
}

// KAPI validates only the timing. Require the selected encoding, depth and packing as well.
static bool validateOutput(nvkms_per_open *open,
                           const NVOutputState &output,
                           NvKmsKapiDisplay display,
                           const NvModeTimings &wire,
                           uint32_t format,
                           uint32_t bpc,
                           bool yuv420,
                           bool allowLegacyRgb) {
    auto &params = open->preflight.scratch;
    memset(&params, 0, sizeof(params));
    auto &request = params.request;
    request.deviceHandle = output.query.device;
    request.dispHandle = output.query.disp;
    request.dpyId = nvNvU32ToDpyId(display);
    request.mode.timings = wire;
    request.modeValidation.overrides = NVKMS_MODE_VALIDATION_NO_RRX1K_CHECK;
    if (allowLegacyRgb) {
        request.modeValidation.overrides |= NVKMS_MODE_VALIDATION_NO_HDMI2_CHECK;
    }
    request.dpyOutputColor.formatSpecified = yuv420 ? NV_FALSE : NV_TRUE;
    request.dpyOutputColor.format = yuv420 ? NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN
                                           : static_cast<NvKmsDpyAttributeRequestedColorFormatValue>(format);
    request.dpyOutputColor.bpcSpecified = NV_TRUE;
    request.dpyOutputColor.bpc = static_cast<NvKmsDpyAttributeColorBpcValue>(bpc);
    auto submit = [&]() {
        return nvKmsIoctl(open->nvkmsData, NVKMS_IOCTL_VALIDATE_MODE, reinterpret_cast<NvU64>(&params), sizeof(params));
    };
    const bool reusable = output.cacheable && open->flips.queued == open->flips.dequeued;
    const bool valid = open->preflight.validate(params, reusable, submit, &yuv420);
#ifdef DEBUG
    if (!valid && gDebugLogging) {
        auto &reason = open->preflight.infoString;
        reason[0] = '\0';
        request.pInfoString = nvKmsPointerToNvU64(reason);
        request.infoStringSize = sizeof(reason);
        submit();
        reason[sizeof(reason) - 1] = '\0';
        NVRM_DBG("Display 0x%x rejected format=%u bpc=%u 420=%u: %s", display, format, bpc, yuv420, reason);
    }
#endif
    return valid;
}

static void configureHdmi(const NVT_EDID_INFO &info,
                          const NVDisplayClassLimits &limits,
                          bool nativeHdmi,
                          NVRMOutputCaps &caps) {
    const auto &cea = info.ext861;
    const auto &cea2 = info.ext861_2;
    caps.selectableRange = cea.valid.VCDB && (cea.video_capability & NVT_CEA861_VCDB_QS_MASK);
    static constexpr uint32_t kMaxTmdsKHz = 600000U;
    static constexpr uint32_t kHdmi20MinTmdsKHz = 340000U;
    static constexpr uint32_t kEdidClockUnitKHz = 5000U;
    const auto sinkKHz = info.hdmiLlcInfo.effective_tmds_clock * kEdidClockUnitKHz;
    // NVKMS raises the reported clock above TMDS only after assessing the FRL link.
    const bool frl = nativeHdmi && limits.supportsFrl && info.hdmiForumInfo.max_FRL_Rate && caps.tmdsKHz > kMaxTmdsKHz;
    if (frl) {
        caps.tmdsKHz = 0;
        if (!limits.supportsFrl422) {
            caps.tmds422KHz = NV_MIN(kMaxTmdsKHz, NV_MAX(sinkKHz, kHdmi20MinTmdsKHz));
        }
    } else {
        // KAPI can report 340 MHz even when a legacy HDMI sink specifies a lower clock.
        caps.tmdsKHz = NV_MIN(caps.tmdsKHz, kMaxTmdsKHz);
        if (sinkKHz) {
            caps.tmdsKHz = NV_MIN(caps.tmdsKHz, sinkKHz);
        }
    }
    const auto flags = cea.basic_caps | cea2.basic_caps;
    if (!info.hdmiLlcInfo.dc_30_bit) {
        caps.depths &= ~NVRMOutputCaps::allDepths(kIOBitsPerColorComponent10);
    }
    if (!info.hdmiLlcInfo.dc_36_bit) {
        constexpr uint32_t kDepth12 = kIOBitsPerColorComponent12;
        caps.depths &= ~(kDepth12 | (kDepth12 << NVRMOutputCaps::k444));
    }
    if (!(flags & NVT_CEA861_CAP_YCbCr_444)) {
        caps.depths &= ~(NVRMOutputCaps::kLaneMask << NVRMOutputCaps::k444);
    } else if (!info.hdmiLlcInfo.dc_y444) {
        caps.depths &= ~(kDeepColor << NVRMOutputCaps::k444);
    }
    if (!(flags & NVT_CEA861_CAP_YCbCr_422)) {
        caps.depths &= ~(NVRMOutputCaps::kLaneMask << NVRMOutputCaps::k422);
    }
}

static bool buildOutputModes(nvkms_per_open *open,
                             NVOutputState &output,
                             NvKmsKapiDisplay display,
                             const NVT_EDID_INFO &info,
                             NVRMOutputCaps &caps) {
    if (!info.total_timings) {
        return true;
    }
    if (info.total_timings > NVT_EDID_MAX_TOTAL_TIMING) {
        return false;
    }
    auto *modes = static_cast<NVOutputMode *>(IOMallocZero(sizeof(NVOutputMode) * info.total_timings));
    if (!modes) {
        return false;
    }
    output.modes = modes;
    output.count = info.total_timings;
    output.preferCta = caps.hdmi && info.hdmiForumInfo.uhd_vic;
    for (uint32_t i = 0; i < output.count; ++i) {
        const auto &timing = info.timing[i];
        auto &mode = modes[i];
        const auto status = timing.etc.status;
        mode.standard = NVT_IS_CTA861(status);
        if (mode.standard && !NVT_TIMING_IS_OVT(timing.etc.flag) && !NVT_FRR_TIMING_IS_OVT(timing.etc.flag)) {
            auto vic = static_cast<uint8_t>(NVT_GET_CEA_FORMAT(status));
            if (!vic && NVT_GET_TIMING_STATUS_SEQ(status) == NVT_CEA861_640X480P_59940HZ_4X3) {
                vic = NVT_CEA861_640X480P_59940HZ_4X3;
            }
            mode.ctaVic = vic;
        }
        NVT_TIMINGtoNvModeTimings(&timing, &mode.timing);
        if (!caps.hdmi) {
            continue;
        }
        // Without selectable quantization the sink interprets the AVI default by CTA video code.
        mode.limited = !caps.selectableRange && NVT_GET_CEA_FORMAT(timing.etc.status) > 1;
        if (!IS_BPC_SUPPORTED_COLORFORMAT(timing.etc.yuv420.bpcs) ||
            ((timing.HSyncWidth | timing.HFrontPorch | timing.HVisible | timing.HTotal | timing.VVisible) & 1U)) {
            continue;
        }
        caps.yuv420 = true;
        if (IS_BPC_SUPPORTED_COLORFORMAT(timing.etc.rgb444.bpcs) && info.hdmiForumInfo.max_TMDS_char_rate) {
            continue;
        }
        const bool fits = !caps.tmdsKHz || mode.timing.pixelClockHz <= 1000ULL * caps.tmdsKHz;
        mode.preferRgb =
            !(info.ext861.valid.SCDB || info.ext861_2.valid.SCDB) &&
            timing.etc.rgb444.bpc.bpc8 &&
            fits &&
            validateOutput(
                open, output, display, mode.timing, NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_RGB, 8U, false, true);
        mode.needs420 = !mode.preferRgb;
    }
    // Keep EDID probes and dynamic DP bandwidth checks live.
    output.cacheable = caps.hdmi;
    return true;
}

static void readVrrRange(const NVT_EDID_INFO &edid, bool hdmi, NVRMVrrRange &range) {
    const auto protocol = hdmi ? NVT_PROTOCOL_HDMI : NVT_PROTOCOL_DP;
    range.hdmi = hdmi;
    // Ask for the range independent of any nominal-rate-specific DisplayID descriptor.
    range.minimum = NvTiming_GetVrrFmin(&edid, nullptr, UINT32_MAX, protocol);
    if (hdmi) {
        range.maximum = edid.hdmiForumInfo.vrr_max;
        return;
    }
    const auto &id = edid.ext_displayid20;
    static_assert(sizeof(range.rates) / sizeof(range.rates[0]) >= NVT_ADAPTIVE_SYNC_DESCRIPTOR_MAX_COUNT);
    for (uint32_t i = 0; i < id.total_adaptive_sync_descriptor && i < NVT_ADAPTIVE_SYNC_DESCRIPTOR_MAX_COUNT; ++i) {
        auto &rate = range.rates[i];
        rate.nominal = id.adaptive_sync_descriptor[i].max_rr;
        rate.minimum = NvTiming_GetVrrFmin(&edid, nullptr, rate.nominal, protocol);
    }
}

static uint32_t decodeCtaPeak(uint8_t code) {
    // CTA luminance is 50 * 2^(code/32) cd/m². Keep the fractional octave in Q16.
    static constexpr uint32_t base[] {3276800, 3348553, 3421876, 3496806, 3573376, 3651622, 3731583, 3813294,
                                      3896794, 3982123, 4069320, 4158426, 4249484, 4342535, 4437625, 4534796,
                                      4634095, 4735568, 4839264, 4945230, 5053516, 5164174, 5277255, 5392812,
                                      5510899, 5631572, 5754887, 5880903, 6009678, 6141273, 6275749, 6413170};
    return ((base[code & 31U] << (code >> 5U)) + 32768U) >> 16U;
}

static NvKmsHDRStaticMetadata desktopHdrMetadata(const NVT_HDR_STATIC_METADATA &hdr) {
    // BT.2020 primaries and D65 in units of 0.00002, for desktop PQ without content metadata.
    NvKmsHDRStaticMetadata data {{{35400, 14600}, {8500, 39850}, {6550, 2300}}, {15635, 16450}};
    const uint32_t peak = hdr.max_cll ? decodeCtaPeak(hdr.max_cll) : 1000U;
    const uint32_t minLevel = (100ULL * peak * hdr.min_cll * hdr.min_cll + 32512U) / 65025U;
    // EDID describes the sink. Leave content MaxCLL and MaxFALL unknown until supplied by the source.
    data.maxDisplayMasteringLuminance = peak > 10000U ? 10000U : peak;
    data.minDisplayMasteringLuminance = minLevel > UINT16_MAX ? UINT16_MAX : minLevel;
    return data;
}

bool nvkmsReadOutput(NVRMOpenAdapter *adapter,
                     NvKmsKapiDevice *device,
                     NvKmsKapiDynamicDisplayParams &display,
                     const NVRMConnectorEntry *connector,
                     NVRMOutputCaps &result) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    auto *output = open ? open->output(display.handle) : nullptr;
    if (!output) {
        return false;
    }
    output->pending.clear();
    const auto &query = output->probe;
    if (!display.connected || !query.device || display.edid.bufferSize > sizeof(display.edid.buffer)) {
        return false;
    }
    const auto &formats = query.formats;
    const auto signal = connector ? connector->signalFormat : NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
    NVRMOutputCaps caps {};
    caps.depths = depthBits(formats.rgb444.minBpc, formats.rgb444.maxBpc) |
                  (depthBits(formats.yuv444.minBpc, formats.yuv444.maxBpc) << NVRMOutputCaps::k444) |
                  (depthBits(formats.yuv422.minBpc, formats.yuv422.maxBpc) << NVRMOutputCaps::k422);
    caps.hdmi = signal == NVKMS_CONNECTOR_SIGNAL_FORMAT_TMDS && formats.yuv444.maxBpc;
    const auto limits = NVDisplayClassLimits::forClass(adapter->info.classes.clsDisplay);
    if (caps.hdmi) {
        caps.tmdsKHz = query.maxPixelClockKHz;
        if (!caps.tmdsKHz) {
            return false;
        }
        if (!limits.supportsHdmi10) {
            caps.depths &= ~NVRMOutputCaps::allDepths(kIOBitsPerColorComponent10);
        }
    }
    NVOutputState replacement {};
    replacement.query = query;
    auto stage = [&] {
        output->pending = replacement;
        result = caps;
        return true;
    };
    if (!display.edid.bufferSize || (!caps.hdmi && signal != NVKMS_CONNECTOR_SIGNAL_FORMAT_DP)) {
        return stage();
    }
    auto *edid = static_cast<NVT_EDID_INFO *>(IOMallocZero(sizeof(NVT_EDID_INFO)));
    if (!edid) {
        return false;
    }
    if (NvTiming_ParseEDIDInfo(display.edid.buffer, display.edid.bufferSize, edid) != NVT_STATUS_SUCCESS) {
        IOFree(edid, sizeof(*edid));
        return stage();
    }
    if (caps.hdmi) {
        configureHdmi(*edid, limits, connector->type == NVKMS_CONNECTOR_TYPE_HDMI, caps);
    } else {
        // DP format limits describe the link. The sink may only accept RGB.
        const auto flags = edid->ext861.basic_caps | edid->ext861_2.basic_caps;
        const bool digital14 = edid->version == NVT_EDID_VER_1_4 && edid->input.isDigital;
        const auto &base = edid->u.feature_ver_1_4_digital;
        if (!(flags & NVT_CEA861_CAP_YCbCr_444) && !(digital14 && base.support_ycrcb_444)) {
            caps.depths &= ~(NVRMOutputCaps::kLaneMask << NVRMOutputCaps::k444);
        }
        if (!(flags & NVT_CEA861_CAP_YCbCr_422) && !(digital14 && base.support_ycrcb_422)) {
            caps.depths &= ~(NVRMOutputCaps::kLaneMask << NVRMOutputCaps::k422);
        }
    }
    if (display.vrrSupported) {
        readVrrRange(*edid, caps.hdmi, caps.vrr);
    }
    const auto &hdr = edid->hdr_static_metadata_info;
    caps.audio = hasAudio(edid->ext861) || hasAudio(edid->ext861_2);
    if (query.supportsHDR && hdr.supported_eotf.smpte_st_2084_eotf && hdr.static_metadata_type == 1) {
        caps.hdrDepths = caps.depths & NVRMOutputCaps::allDepths(kDeepColor);
        if (caps.hdmi) {
            const auto colors = edid->ext861.colorimetry.byte1 | edid->ext861_2.colorimetry.byte1;
            if (!(colors & NVT_CEA861_COLORIMETRY_BT2020YCC)) {
                caps.hdrDepths &= NVRMOutputCaps::kLaneMask;
            }
            if (!(colors & NVT_CEA861_COLORIMETRY_BT2020RGB)) {
                caps.hdrDepths &= ~NVRMOutputCaps::kLaneMask;
            }
        }
        caps.hdrMetadata = desktopHdrMetadata(hdr);
    }
    const bool ready = buildOutputModes(open, replacement, display.handle, *edid, caps);
    IOFree(edid, sizeof(*edid));
    if (!ready) {
        replacement.clear();
        return false;
    }
    return stage();
}

void nvkmsFinalizeOutput(NvKmsKapiDevice *device, NvKmsKapiDisplay display, bool commit) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    auto *output = open ? open->output(display) : nullptr;
    if (!output || !output->pending.query.device) {
        return;
    }
    if (!commit) {
        output->pending.clear();
        return;
    }
    output->active.clear();
    output->active = output->pending;
    output->pending = NVOutputState {};
    open->preflight.invalidate();
}

bool nvkmsApplyHead(NVRMOpenAdapter *adapter,
                    NvKmsKapiDevice *device,
                    uint32_t head,
                    bool limited,
                    const NVRMDisplayViewport &viewport,
                    bool validate) {
    auto &scratch = *adapter->displayFlipScratch;
    const auto apply = [&] {
        const auto modeset = adapter->nvkmsKapiTable.applyModeSetConfig;
        if (validate) {
            if (!modeset(device, &scratch.cfg, &scratch.reply, NV_FALSE) ||
                scratch.reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS)
                return false;
            memset(&scratch.reply, 0, sizeof(scratch.reply));
        }
        return modeset(device, &scratch.cfg, &scratch.reply, NV_TRUE) != NV_FALSE;
    };
    if (!limited && (!viewport.input.width || !scratch.cfg.headRequestedConfig[head].flags.modeChanged)) {
        return apply();
    }
    // KAPI omits range and fixes the input viewport to the raster. Scope both to this serialized modeset.
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    if (!open) {
        return false;
    }
    open->modeset = decltype(open->modeset) {1U << head, limited, viewport};
    guard.unlock();
    const bool ok = apply();
    guard.lock();
    open->modeset = decltype(open->modeset) {};
    return ok;
}

static NvModeTimings outputTimings(const NvKmsKapiDisplayModeTimings &timing) {
    NvModeTimings wire {};
    wire.pixelClockHz = timing.pixelClockHz;
    wire.hVisible = timing.hVisible;
    wire.hSyncStart = timing.hSyncStart;
    wire.hSyncEnd = timing.hSyncEnd;
    wire.hTotal = timing.hTotal;
    wire.hSkew = timing.hSkew;
    wire.vVisible = timing.vVisible;
    wire.vSyncStart = timing.vSyncStart;
    wire.vSyncEnd = timing.vSyncEnd;
    wire.vTotal = timing.vTotal;
    wire.interlaced = timing.flags.interlaced;
    wire.doubleScan = timing.flags.doubleScan;
    wire.hSyncPos = timing.flags.hSyncPos;
    wire.hSyncNeg = timing.flags.hSyncNeg;
    wire.vSyncPos = timing.flags.vSyncPos;
    wire.vSyncNeg = timing.flags.vSyncNeg;
    wire.RRx1k = timing.refreshRate;
    wire.sizeMM.w = timing.widthMM;
    wire.sizeMM.h = timing.heightMM;
    return wire;
}

uint8_t nvkmsLookupCtaVic(NvKmsKapiDevice *device,
                          NvKmsKapiDisplay display,
                          const NvKmsKapiDisplayModeTimings &timing) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    const auto *output = open ? open->output(display) : nullptr;
    if (!output) {
        return 0;
    }
    const auto &profile = output->enumerating();
    const auto wire = outputTimings(timing);
    uint8_t vic = 0;
    // Aspect-ratio variants can share one wire timing. Prefer the lowest advertised code.
    for (uint32_t i = 0; i < profile.count; ++i) {
        const auto &mode = profile.modes[i];
        if (mode.ctaVic && (!vic || mode.ctaVic < vic) && NvModeTimingsMatch(&mode.timing, &wire, NV_TRUE, NV_TRUE)) {
            vic = mode.ctaVic;
        }
    }
    return vic;
}

bool nvkmsValidateWire(NvKmsKapiDevice *device,
                       NvKmsKapiDisplay display,
                       const NvKmsKapiDisplayModeTimings &timing,
                       uint32_t format,
                       uint32_t bpc,
                       bool yuv420) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    auto *output = open ? open->output(display) : nullptr;
    if (!output || !output->active.query.device) {
        return false;
    }
    const auto wire = outputTimings(timing);
    const auto *mode = output->active.find(wire);
    return validateOutput(open, output->active, display, wire, format, bpc, yuv420, mode && mode->preferRgb);
}

bool nvkmsNeeds420(NvKmsKapiDevice *device,
                   NvKmsKapiDisplay display,
                   const NvKmsKapiDisplayModeTimings &timing,
                   bool staged) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    auto *output = open ? open->output(display) : nullptr;
    if (!output) {
        return false;
    }
    const auto &profile = staged ? output->enumerating() : output->active;
    const auto *mode = profile.find(outputTimings(timing));
    return mode && mode->needs420;
}

bool nvkmsHasValidated420(NvKmsKapiDevice *device, NvKmsKapiDisplay display) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    const auto *output = open ? open->output(display) : nullptr;
    return output && output->enumerating().validated420;
}

bool nvkmsNeedsLimitedRgb(NvKmsKapiDevice *device,
                          NvKmsKapiDisplay display,
                          const NvKmsKapiDisplayModeTimings &timing) {
    NVScopedLock guard(getNvkmsLock());
    auto *open = findKapiOpenLocked(device);
    auto *output = open ? open->output(display) : nullptr;
    const auto *mode = output ? output->active.find(outputTimings(timing)) : nullptr;
    return mode && mode->limited;
}

static NvMuxState panelRouteLocked(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display) {
    NvKmsQueryDispParams disp {};
    const auto id = nvNvU32ToDpyId(display);
    if (!displayIoctlLocked(adapter, NVKMS_IOCTL_QUERY_DISP, disp) || !nvDpyIdIsInDpyIdList(id, disp.reply.validDpys))
        return MUX_STATE_UNKNOWN;
    // NVKMS reports MUX state only for routes that completed MUX initialization.
    if (!nvDpyIdIsInDpyIdList(id, disp.reply.muxDpys))
        return MUX_STATE_DISCRETE;
    NvKmsGetMuxStateParams mux {};
    mux.request.dpyId = id;
    if (!displayIoctlLocked(adapter, NVKMS_IOCTL_GET_MUX_STATE, mux))
        return MUX_STATE_UNKNOWN;
    return mux.reply.state;
}

static bool ownsPanelLocked(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display) {
    return panelRouteLocked(adapter, display) == MUX_STATE_DISCRETE;
}

NvMuxState nvkmsPanelRoute(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display) {
    NVScopedLock guard(getNvkmsLock());
    return panelRouteLocked(adapter, display);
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

NVRMReadbackLinkState nvkmsReadLinkState(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display) {
    NVRMReadbackLinkState state {};
    // NVKMS has no unknown signal enumerator. Zero denotes LVDS.
    constexpr auto unknown = NV_KMS_DPY_ATTRIBUTE_DIGITAL_SIGNAL_DSI + 1;
    state.digitalSignal = static_cast<NvKmsDpyAttributeDigitalSignalValue>(unknown);
    auto *lock = getNvkmsLock();
    if (!adapter || !display || !lock) {
        return state;
    }
    NVScopedLock guard(lock);
    int64_t format, bpc, range, signal;
    if (!getDpyAttributeLocked(adapter, display, NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT, &format) ||
        !getDpyAttributeLocked(adapter, display, NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC, &bpc) ||
        !getDpyAttributeLocked(adapter, display, NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_RANGE, &range) ||
        format < NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_RGB ||
        format > NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_YCbCr420 ||
        bpc < NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_6 ||
        bpc > NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_MAX ||
        (bpc & 1) ||
        range < NV_KMS_DPY_ATTRIBUTE_COLOR_RANGE_FULL ||
        range > NV_KMS_DPY_ATTRIBUTE_COLOR_RANGE_LIMITED) {
        return state;
    }
    state.format = static_cast<NvKmsDpyAttributeCurrentColorFormatValue>(format);
    state.bpc = static_cast<NvKmsDpyAttributeColorBpcValue>(bpc);
    state.range = static_cast<NvKmsDpyAttributeColorRangeValue>(range);
    if (getDpyAttributeLocked(adapter, display, NV_KMS_DPY_ATTRIBUTE_DIGITAL_SIGNAL, &signal) &&
        signal >= 0 &&
        signal < unknown) {
        state.digitalSignal = static_cast<NvKmsDpyAttributeDigitalSignalValue>(signal);
    }
    state.valid = true;
    return state;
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

// The operation exclusively owns the adapter's backlight state, including its ACPI references.
// The wait lock is never held across firmware calls.
class NVBacklightOperation {
public:
    explicit NVBacklightOperation(NVRMOpenAdapter *adapter) : _adapter(adapter) {
        NVScopedLock guard(adapter->backlightLock);
        while (adapter->backlightBusy) {
            IOLockSleep(adapter->backlightLock, &adapter->backlightBusy, THREAD_UNINT);
        }
        adapter->backlightBusy = true;
    }

    ~NVBacklightOperation() {
        NVScopedLock guard(_adapter->backlightLock);
        _adapter->backlightBusy = false;
        IOLockWakeup(_adapter->backlightLock, &_adapter->backlightBusy, true);
    }

    NVBacklightOperation(const NVBacklightOperation &) = delete;
    NVBacklightOperation &operator=(const NVBacklightOperation &) = delete;

    void reset(uint32_t head);
    bool probe(NvKmsKapiDisplay display, uint32_t head, bool isDp, uint32_t &percent);
    bool set(NvKmsKapiDisplay display, uint32_t percent, bool restore);

private:
    enum class Result { Ready, Unavailable, Detached };

    // Firmware can sleep while the MUX moves. Only an unavailable backend permits trying the next one.
    template <typename F> Result firmware(NVScopedLock &route, NvKmsKapiDisplay display, F call) const {
        route.unlock();
        const bool ok = call();
        route.lock();
        if (!ownsPanelLocked(_adapter, display)) {
            return Result::Detached;
        }
        return ok ? Result::Ready : Result::Unavailable;
    }

    bool selectBackend(NVRMBacklightState &candidate, bool isDp);

    NVRMOpenAdapter *const _adapter;
};

static void releaseBacklight(NVRMBacklightState &state) {
    OSSafeReleaseNULL(state.acpiLcdDev);
    OSSafeReleaseNULL(state.acpiLevels);
}

void NVBacklightOperation::reset(uint32_t head) {
    auto &state = _adapter->backlight;
    if (head == NVKMS_KAPI_MAX_HEADS || state.head == head) {
        releaseBacklight(state);
        state = NVRMBacklightState {};
    }
}

void nvkmsResetBacklight(NVRMOpenAdapter *adapter, uint32_t head) {
    if (adapter && adapter->backlightLock) {
        NVBacklightOperation(adapter).reset(head);
    }
}

static bool panelAux(
    NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t address, bool write, uint8_t *data, uint32_t size) {
    NVScopedLock bus(adapter->displayI2cLock);
    uint32_t length = size;
    return !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE) &&
           rmDisplayDpAuxNative(adapter, display, address, write, data, &length) == kIOReturnSuccess &&
           length == size;
}

static uint32_t edpRawLevel(const NVRMBacklightState &state, uint32_t percent) {
    const uint32_t value = (percent * state.edpAuxMaxVal + 50U) / 100U;
    return (value || !percent ? value : 1U) << state.edpAuxShift;
}

static uint32_t readEdpLevel(const NVRMBacklightState &state, const uint8_t *bytes) {
    return state.edpAuxBytes == 2U ? (static_cast<uint32_t>(bytes[0]) << 8) | bytes[1] : bytes[0];
}

static bool writeEdpLevel(NVRMOpenAdapter *adapter, const NVRMBacklightState &state, uint32_t raw) {
    uint8_t bytes[2] {static_cast<uint8_t>(raw >> 8), static_cast<uint8_t>(raw)};
    return panelAux(adapter, state.display, 0x722U, true, bytes + 2U - state.edpAuxBytes, state.edpAuxBytes);
}

static bool restoreEdpControl(
    NVRMOpenAdapter *adapter, const NVRMBacklightState &state, uint8_t mode, uint8_t ctrl, bool enable) {
    if ((mode & 3U) != state.edpAuxMode) {
        mode = static_cast<uint8_t>((mode & ~3U) | state.edpAuxMode);
        if (!panelAux(adapter, state.display, 0x721U, true, &mode, 1U)) {
            return false;
        }
    }
    if (state.edpAuxEnCap && ((ctrl & 1U) != 0) != enable) {
        ctrl ^= 1U;
        return panelAux(adapter, state.display, 0x720U, true, &ctrl, 1U);
    }
    return true;
}

static bool configureEdpAuxBacklight(NVRMOpenAdapter *adapter,
                                     NVRMBacklightState &panel,
                                     const uint8_t *cap,
                                     const uint8_t *regs) {
    const auto &old = adapter->backlight;
    auto state = panel;
    state.edpAuxBytes = FLD_TEST_DRF(_DPCD, _EDP_BKLGHT_ADJUST_CAP, _BRIGHT_AUX_BYTE_CNT, _2B, cap[2]) ? 2U : 1U;
    state.edpAuxEnCap = FLD_TEST_DRF(_DPCD, _EDP_GENERAL_CAP1, _BKLGHT_AUX_EN_CAP, _YES, cap[1]);
    const uint32_t width = state.edpAuxBytes * 8U;
    const uint32_t alignment = (cap[3] >> 1) & 3U;
    const uint32_t minBits = regs[5] & 31U;
    const uint32_t maxBits = regs[6] & 31U;
    uint32_t bits = regs[4] & 31U;
    if (bits < minBits && minBits <= maxBits && maxBits <= width) {
        bits = minBits;
    }
    // Byte count specifies the wire width. Only an explicit alignment locates a narrower PWM field.
    if (!bits || bits > width || (alignment != 1U && alignment != 2U)) {
        bits = width;
    }
    state.edpAuxShift = alignment == 1U ? static_cast<uint8_t>(width - bits) : 0U;
    state.edpAuxMaxVal = (1U << bits) - 1U;
    const uint32_t raw = readEdpLevel(state, regs + 2);
    const uint32_t value = (raw >> state.edpAuxShift) & state.edpAuxMaxVal;
    state.lastPercent = (value * 100U + state.edpAuxMaxVal / 2U) / state.edpAuxMaxVal;
    if (value && !state.lastPercent) {
        state.lastPercent = 1U;
    }
    // A TCON reset can change product mode to either PWM or plain AUX.
    const uint8_t mode = regs[1] & 3U;
    const bool resume = old.backend == kNVRMBacklightEdpAux && old.display == state.display;
    state.edpAuxMode = mode == 3U || (resume && old.edpAuxMode == 3U) ? 3U : 2U;
    if (mode < 2U) {
        // Preload AUX brightness before leaving PWM mode so switching does not blank the panel.
        uint32_t preload = raw;
        if (resume || !value) {
            state.lastPercent = resume ? old.lastPercent : 80U;
            preload = edpRawLevel(state, state.lastPercent);
        }
        if (!writeEdpLevel(adapter, state, preload)) {
            return false;
        }
    }
    if (!restoreEdpControl(adapter, state, regs[1], regs[0], state.lastPercent != 0)) {
        return false;
    }
    state.backend = kNVRMBacklightEdpAux;
    panel = state;
    return true;
}

static bool setEdpAuxBacklight(NVRMOpenAdapter *adapter,
                               const NVRMBacklightState &state,
                               uint32_t percent,
                               bool restore) {
    const uint32_t raw = edpRawLevel(state, percent);
    uint8_t regs[4] {};
    const bool updateEnable = state.edpAuxEnCap && ((percent == 0) != (state.lastPercent == 0));
    if (restore || updateEnable) {
        const uint32_t length = restore ? 2U + state.edpAuxBytes : 1U;
        if (!panelAux(adapter, state.display, 0x720U, false, regs, length)) {
            return false;
        }
    }
    if ((!restore || readEdpLevel(state, regs + 2) != raw) && !writeEdpLevel(adapter, state, raw)) {
        return false;
    }
    if (!restore && !updateEnable) {
        return true;
    }
    return restoreEdpControl(adapter, state, restore ? regs[1] : state.edpAuxMode, regs[0], percent != 0);
}

// _BCL begins with the AC and battery defaults. Only the remaining levels are selectable.
static constexpr unsigned kBclDefaultCount = 2;

// The iterator retains a snapshot. A live LCD may have detached from the GPU since discovery.
static bool isCurrentAcpiLcd(NVRMOpenAdapter *adapter, IOACPIPlatformDevice *lcd) {
    const auto *plane = IORegistryEntry::getPlane("IOACPIPlane");
    auto *gpu = plane ? findPciAcpiDevice(adapter->pciDevice) : nullptr;
    if (!gpu) {
        return false;
    }
    const bool current = !lcd->isInactive() && gpu->isChild(lcd, plane);
    gpu->release();
    return current;
}

static bool probeAcpiLcdBacklight(NVRMOpenAdapter *adapter, NVRMBacklightState &state) {
    IOACPIPlatformDevice *gpu = findPciAcpiDevice(adapter->pciDevice);
    if (!gpu) {
        return false;
    }
    const IORegistryPlane *plane = IORegistryEntry::getPlane("IOACPIPlane");
    OSIterator *iter = plane ? gpu->getChildIterator(plane) : nullptr;
    IOACPIPlatformDevice *lcd = nullptr;
    if (iter) {
        while (auto *obj = iter->getNextObject()) {
            if (!obj->metaCast("IOACPIPlatformDevice")) {
                continue;
            }
            auto *child = static_cast<IOACPIPlatformDevice *>(obj);
            if (child->isInactive() ||
                !gpu->isChild(child, plane) ||
                child->validateObject("_BCL") != kIOReturnSuccess ||
                child->validateObject("_BCM") != kIOReturnSuccess) {
                continue;
            }
            // The NVKMS display handle cannot disambiguate multiple ACPI outputs.
            if (lcd) {
                lcd = nullptr;
                break;
            }
            lcd = child;
        }
        if (lcd) {
            lcd->retain();
        }
        iter->release();
    }
    gpu->release();
    if (!lcd) {
        return false;
    }
    state.acpiLcdDev = lcd;
    OSObject *result = nullptr;
    if (lcd->isInactive() ||
        lcd->evaluateObject("_BCL", &result) != kIOReturnSuccess ||
        !OSDynamicCast(OSArray, result)) {
        OSSafeReleaseNULL(result);
        return false;
    }
    state.acpiLevels = static_cast<OSArray *>(result);
    const unsigned count = state.acpiLevels->getCount();
    uint32_t lo = UINT32_MAX, hi = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto *num = OSDynamicCast(OSNumber, state.acpiLevels->getObject(i));
        if (!num || num->unsigned64BitValue() > UINT8_MAX) {
            return false;
        }
        if (i < kBclDefaultCount) {
            continue;
        }
        const uint32_t value = num->unsigned32BitValue();
        lo = value < lo ? value : lo;
        hi = value > hi ? value : hi;
    }
    if (lo >= hi || lcd->isInactive()) {
        return false;
    }
    const auto levelAt = [&](unsigned i) {
        return static_cast<const OSNumber *>(state.acpiLevels->getObject(i))->unsigned32BitValue();
    };
    UInt64 current = 0;
    bool measured = false;
    if (lcd->evaluateInteger("_BQC", &current) == kIOReturnSuccess) {
        for (unsigned i = 0; i < count; ++i) {
            if (current == levelAt(i)) {
                measured = true;
                break;
            }
        }
    }
    if (!measured) {
        bool acPlugged = true;
        queryPowerSource(&acPlugged, nullptr);
        current = levelAt(acPlugged ? 0 : 1);
    }
    if (!isCurrentAcpiLcd(adapter, lcd)) {
        return false;
    }
    const auto seed = current < lo ? lo : (current > hi ? hi : current);
    state.acpiMin = lo;
    state.acpiMax = hi;
    state.lastPercent = static_cast<uint32_t>(((seed - lo) * 100ULL + (hi - lo) / 2U) / (hi - lo));
    state.backend = kNVRMBacklightAcpiLcd;
    return true;
}

static bool setAcpiLcdBacklight(NVRMOpenAdapter *adapter, const NVRMBacklightState &state, uint32_t percent) {
    // Compare in hundredths of a level so rounding cannot move the nearest step or break a tie.
    const uint32_t target = (state.acpiMax - state.acpiMin) * percent;
    uint32_t best = state.acpiMin;
    uint32_t distance = target;
    for (unsigned i = kBclDefaultCount; i < state.acpiLevels->getCount(); ++i) {
        const auto *num = static_cast<OSNumber *>(state.acpiLevels->getObject(i));
        const uint32_t level = num->unsigned32BitValue();
        const uint32_t scaled = (level - state.acpiMin) * 100U;
        const uint32_t delta = scaled > target ? scaled - target : target - scaled;
        if (delta < distance || (delta == distance && level < best)) {
            best = level;
            distance = delta;
        }
    }

    OSNumber *arg = OSNumber::withNumber(static_cast<uint64_t>(best), 32);
    if (!arg) {
        return false;
    }
    OSObject *params[1] {arg};
    const bool ok = isCurrentAcpiLcd(adapter, state.acpiLcdDev) &&
                    !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE) &&
                    state.acpiLcdDev->evaluateObject("_BCM", nullptr, params, 1) == kIOReturnSuccess;
    arg->release();
    return ok;
}

static bool getNvkmsBacklightLocked(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t &percent) {
    int64_t current = 0;
    if (!getDpyAttributeLocked(adapter, display, NV_KMS_DPY_ATTRIBUTE_BACKLIGHT_BRIGHTNESS, &current)) {
        NVRM_DBG("NVKMS backlight GET failed");
        return false;
    }
    if (current < 0 || current > 100) {
        NVRM_DBG("NVKMS backlight GET out of range");
        return false;
    }
    percent = static_cast<uint32_t>(current);
    return true;
}

static bool probeNvkmsBacklightLocked(NVRMOpenAdapter *adapter, NVRMBacklightState &state) {
    NvKmsGetDpyAttributeValidValuesParams caps {};
    caps.request.dpyId = nvNvU32ToDpyId(state.display);
    caps.request.attribute = NV_KMS_DPY_ATTRIBUTE_BACKLIGHT_BRIGHTNESS;
    const auto &values = caps.reply.common;
    if (!displayIoctlLocked(adapter, NVKMS_IOCTL_GET_DPY_ATTRIBUTE_VALID_VALUES, caps)) {
        NVRM_DBG("head[%u]: NVKMS backlight caps unavailable", state.head);
        return false;
    }
    if (!values.readable ||
        !values.writable ||
        values.type != NV_KMS_ATTRIBUTE_TYPE_RANGE ||
        values.u.range.min != 0 ||
        values.u.range.max != 100) {
        NVRM_DBG("head[%u]: NVKMS backlight caps lack read/write or percent range", state.head);
        return false;
    }
    if (!getNvkmsBacklightLocked(adapter, state.display, state.lastPercent)) {
        return false;
    }
    state.backend = kNVRMBacklightNvkms;
    return true;
}

bool NVBacklightOperation::selectBackend(NVRMBacklightState &candidate, bool isDp) {
    NVScopedLock route(getNvkmsLock());
    if (!ownsPanelLocked(_adapter, candidate.display)) {
        return false;
    }
    if (probeNvkmsBacklightLocked(_adapter, candidate)) {
        return true;
    }

    if (isDp) {
        uint8_t cap[NV_DPCD_EDP_GENERAL_CAP3 - NV_DPCD_EDP_REV] {};
        uint8_t regs[NV_DPCD_EDP_PWMGEN_BIT_CNT_CAP_MAX - NV_DPCD_EDP_DISPLAY_CTL + 1] {};
        // Losing the MUX after the reads rules out both AUX writes and LCD fallback for this probe.
        auto result = firmware(route, candidate.display, [&] {
            return panelAux(_adapter, candidate.display, NV_DPCD_EDP_REV, false, cap, sizeof(cap)) &&
                   cap[0] >= NV_DPCD_EDP_REV_VAL_1_2 &&
                   FLD_TEST_DRF(_DPCD, _EDP_GENERAL_CAP1, _TCON_BKLGHT_ADJUST_CAP, _YES, cap[1]) &&
                   FLD_TEST_DRF(_DPCD, _EDP_BKLGHT_ADJUST_CAP, _BRIGHT_AUX_SET_CAP, _YES, cap[2]) &&
                   panelAux(_adapter, candidate.display, NV_DPCD_EDP_DISPLAY_CTL, false, regs, sizeof(regs));
        });
        if (result == Result::Ready) {
            result = firmware(
                route, candidate.display, [&] { return configureEdpAuxBacklight(_adapter, candidate, cap, regs); });
        }
        if (result != Result::Unavailable) {
            return result == Result::Ready;
        }
    }
    return firmware(route, candidate.display, [&] { return probeAcpiLcdBacklight(_adapter, candidate); }) ==
           Result::Ready;
}

bool NVBacklightOperation::probe(NvKmsKapiDisplay display, uint32_t head, bool isDp, uint32_t &percent) {
    NVRMBacklightState candidate {};
    candidate.display = display;
    candidate.head = head;
    const bool ready = selectBackend(candidate, isDp);
    reset(NVKMS_KAPI_MAX_HEADS);
    if (!ready || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        NVRM_DBG("head[%u]: no usable panel backlight", head);
        releaseBacklight(candidate);
        return false;
    }
    NVRM_DBG("head[%u]: panel backlight via %s",
             head,
             candidate.backend == kNVRMBacklightNvkms    ? "NVKMS"
             : candidate.backend == kNVRMBacklightEdpAux ? "eDP AUX"
                                                         : "ACPI LCD");
    _adapter->backlight = candidate;
    percent = candidate.lastPercent;
    return true;
}

bool nvkmsProbeBacklight(
    NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t head, bool isDp, uint32_t *percent) {
    if (!adapter || !adapter->backlightLock || !display || !percent || head >= NVKMS_KAPI_MAX_HEADS) {
        return false;
    }
    return NVBacklightOperation(adapter).probe(display, head, isDp, *percent);
}

static bool setNvkmsBacklightLocked(NVRMOpenAdapter *adapter,
                                    NvKmsKapiDisplay display,
                                    uint32_t percent,
                                    bool restore) {
    NvKmsSetDpyAttributeParams params {};
    params.request.dpyId = nvNvU32ToDpyId(display);
    params.request.attribute = NV_KMS_DPY_ATTRIBUTE_BACKLIGHT_BRIGHTNESS;
    params.request.value = percent;
    if (restore) {
        uint32_t current = 0;
        if (!getNvkmsBacklightLocked(adapter, display, current)) {
            return false;
        }
        if (current == percent) {
            return true;
        }
    }
    const bool ok = displayIoctlLocked(adapter, NVKMS_IOCTL_SET_DPY_ATTRIBUTE, params);
#ifdef DEBUG
    if (!ok || restore || !percent || percent == 100U) {
        NVRM_DBG("NVKMS backlight SET percent=%u restore=%u ok=%u", percent, restore, ok);
    }
#endif
    return ok;
}

bool NVBacklightOperation::set(NvKmsKapiDisplay display, uint32_t percent, bool restore) {
    auto &state = _adapter->backlight;
    if (state.display != display) {
        return false;
    }
    NVScopedLock route(getNvkmsLock());
    if (!ownsPanelLocked(_adapter, display)) {
        return false;
    }
    if (state.backend == kNVRMBacklightNvkms) {
        if (!setNvkmsBacklightLocked(_adapter, display, percent, restore)) {
            return false;
        }
    } else {
        const auto result = firmware(route, display, [&] {
            if (state.backend == kNVRMBacklightEdpAux) {
                return setEdpAuxBacklight(_adapter, state, percent, restore);
            }
            return state.backend == kNVRMBacklightAcpiLcd && setAcpiLcdBacklight(_adapter, state, percent);
        });
        if (result != Result::Ready) {
            return false;
        }
    }
    state.lastPercent = percent;
    return true;
}

bool nvkmsSetBacklight(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t percent, bool restore) {
    if (!adapter || !adapter->backlightLock || !display || percent > 100U) {
        return false;
    }
    return NVBacklightOperation(adapter).set(display, percent, restore);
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

// kmsLock serializes flip dispatch. Only the submitting thread may use its first yield.
static thread_t gFlipThread = nullptr;
static bool gFlipYielded = false;

struct NVKMSFlipScope {
    NVKMSFlipScope() {
        gFlipYielded = false;
        __atomic_store_n(&gFlipThread, current_thread(), __ATOMIC_RELAXED);
    }

    ~NVKMSFlipScope() { __atomic_store_n(&gFlipThread, nullptr, __ATOMIC_RELAXED); }
};

void nvkms_yield(void) {
    const thread_t owner = __atomic_load_n(&gFlipThread, __ATOMIC_RELAXED);
    // Ring wrap yields before rechecking GET. Keep the timed wait for every retry.
    if (owner && owner == current_thread() && os_semaphore_may_sleep() && !gFlipYielded) {
        gFlipYielded = true;
        thread_block(THREAD_CONTINUE_NULL);
        return;
    }
    os_schedule();
}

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
    auto *rp = static_cast<nvkms_ref_ptr *>(IOMallocZero(sizeof(nvkms_ref_ptr)));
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
    // Primary interrupt callbacks require lock-free retention.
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

nvkms_timer_handle_t *nvkms_alloc_timer(nvkms_timer_proc_t *proc, void *dataPtr, NvU32 dataU32, NvU64 usec) {
    auto *timer = static_cast<nvkms_timer_t *>(IOMallocZero(sizeof(nvkms_timer_t)));
    if (timer == nullptr) {
        return nullptr;
    }
    timer->proc = proc;
    timer->dataPtr = dataPtr;
    timer->dataU32 = dataU32;
    timer->call = thread_call_allocate(nvkmsTimerTrampoline, timer);
    if (!timer->call) {
        nvkmsDestroyTimerObj(timer);
        return nullptr;
    }

    if (usec == 0) {
        thread_call_enter(timer->call);
    } else {
        thread_call_enter_delayed(timer->call, timerDeadline(usec));
    }
    return timer;
}

NvBool nvkms_alloc_timer_with_ref_ptr(nvkms_timer_proc_t *proc,
                                      struct nvkms_ref_ptr *ref_ptr,
                                      NvU32 dataU32,
                                      NvU64 usec) {
    if (!proc) {
        return NV_FALSE;
    }
    auto users = __atomic_load_n(&gDeferredUsers, __ATOMIC_ACQUIRE);
    do {
        if (users & kDeferredClosed) {
            return NV_FALSE;
        }
    } while (
        !__atomic_compare_exchange_n(&gDeferredUsers, &users, users + 1U, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED));

    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(gDeferredLock);
    users = __atomic_sub_fetch(&gDeferredUsers, 1U, __ATOMIC_RELEASE);
    if (users & kDeferredClosed) {
        IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);
        if (users == kDeferredClosed) {
            thread_wakeup(&gDeferredUsers);
        }
        return NV_FALSE;
    }
    const uint64_t epoch = __atomic_load_n(&gDeferredEpoch, __ATOMIC_ACQUIRE);
    const bool immediate = ref_ptr && !dataU32 && !usec;
    NVKMSDeferredNode *node = nullptr;
    if (immediate && proc == nvKmsServiceNonStallInterrupt) {
        // One queued pass samples all request FIFOs and viewport semaphores on this device.
        node = &ref_ptr->pending;
        if (node->item.proc == proc) {
            IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);
            return NV_TRUE;
        }
    } else if (!gDeferredRing[gDeferredTail].item.proc) {
        node = &gDeferredRing[gDeferredTail];
        gDeferredTail = (gDeferredTail + 1U) % kNVKMSDeferredQueueCap;
    } else if (immediate && proc == nvHandleHotplugEventDeferredWork) {
        // Keep separate hotplug reads whenever the ring has space. A later read can recover a failed one.
        node = &ref_ptr->pending;
    }
    if (!node || node->item.proc) {
        ++gDeferredDrops;
        if (proc == nvHandleHotplugEventDeferredWork) {
            ++gHotplugDrops;
        }
        IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);
        return NV_FALSE;
    }
    nvkms_inc_ref(ref_ptr);
    node->item = NVKMSDeferredTimerItem {epoch, proc, ref_ptr, dataU32, usec};
    STAILQ_INSERT_TAIL(&gDeferredQueue, node, link);
    if (!gDeferredDraining) {
        gDeferredDraining = true;
        gDeferredInterrupt->interruptOccurred(nullptr, nullptr, 0);
    }
    IOSimpleLockUnlockEnableInterrupt(gDeferredLock, s);
    return NV_TRUE;
}

void nvkms_free_timer(nvkms_timer_handle_t *handle) {
    if (!handle) {
        return;
    }
    // NVKMS holds the modeset lock here and in the trampoline.
    if (handle->complete || thread_call_cancel(handle->call)) {
        nvkmsDestroyTimerObj(handle);
    } else {
        handle->canceled = true;
        auto *lock = NVRMOpenRegistry::getNvkmsLock();
        IOLockWakeup(lock, lock, false);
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
        if (!pOpenKernel->eventPaused && !pOpenKernel->eventRunning) {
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
        for (auto &output : popen->outputs) {
            output.clear();
        }
        nvKmsClose(popen->nvkmsData);
    }
    thread_call_free(popen->eventCall);
    IOSimpleLockFree(popen->eventLock);
    IOFree(popen, sizeof(nvkms_per_open));
}

static void recordNvkmsOutput(nvkms_per_open *popen, const NvKmsQueryDpyDynamicDataParams &query) {
    auto *output = popen->output(nvDpyIdToNvU32(query.request.dpyId));
    if (!output) {
        return;
    }
    output->pending.clear();
    output->probe = NVOutputQuery {};
    if (query.reply.connected) {
        output->probe = NVOutputQuery {query.reply.supportedOutputColorFormats,
                                       query.reply.maxPixelClockKHz,
                                       query.reply.supportsHDR != NV_FALSE,
                                       query.request.deviceHandle,
                                       query.request.dispHandle};
    }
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
            NVRM_DBG("KmsSetMode head[%u] hw=%u clock=%llu sync=%u,%u",
                     i,
                     head.hwHead,
                     static_cast<unsigned long long>(params.request.disp[0].head[i].mode.timings.pixelClockHz),
                     params.request.disp[0].head[i].mode.timings.hSyncStart,
                     params.request.disp[0].head[i].mode.timings.vSyncStart);
        }
    }
}

static const NVOutputMode *outputMode(nvkms_per_open *open, NvU32 display, const NvModeTimings &wire) {
    auto *profile = open->output(display);
    return profile ? profile->active.find(wire) : nullptr;
}

static void configureOutputModes(nvkms_per_open *open, NvKmsSetModeRequest &request) {
    if (!(request.requestedDispsBitMask & 1U)) {
        return;
    }
    auto &disp = request.disp[0];
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        if (!(disp.requestedHeadsBitMask & (1U << h))) {
            continue;
        }
        auto &head = disp.head[h];
        const bool configuring = (open->modeset.heads & (1U << h)) != 0;
        if (configuring && open->modeset.viewport.input.width) {
            head.viewPortSizeIn = open->modeset.viewport.input;
            head.viewPortOut = open->modeset.viewport.output;
            head.viewPortOutSpecified = NV_TRUE;
        }
        const auto *mode = outputMode(open, nvDpyIdListToNvU32(head.dpyIdList), head.mode.timings);
        if (mode && mode->preferRgb) {
            head.modeValidationParams.overrides |= NVKMS_MODE_VALIDATION_NO_HDMI2_CHECK;
        }
        if (head.colorFormatSpecified && head.colorFormat == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_RGB) {
            head.colorRangeSpecified = NV_TRUE;
            head.colorRange = ((mode && mode->limited) || (configuring && open->modeset.limited))
                                  ? NV_KMS_DPY_ATTRIBUTE_COLOR_RANGE_LIMITED
                                  : NV_KMS_DPY_ATTRIBUTE_COLOR_RANGE_FULL;
        }
    }
}

NvBool nvkms_ioctl_from_kapi(struct nvkms_per_open *popen, NvU32 cmd, void *params_address, const size_t params_size) {
    IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
    if (popen == nullptr || kmsLock == nullptr) {
        return NV_FALSE;
    }
    NVScopedLock guard(kmsLock);
    if (!popen->nvkmsData || !params_address) {
        return NV_FALSE;
    }
    auto submit = [&]() {
        return nvKmsIoctl(popen->nvkmsData, cmd, reinterpret_cast<NvU64>(params_address), params_size);
    };
    if (cmd == NVKMS_IOCTL_FLIP &&
        params_size == sizeof(NvKmsFlipParams) &&
        static_cast<const NvKmsFlipParams *>(params_address)->request.commit) {
        NVKMSFlipScope flip;
        return submit();
    }
    if (cmd == NVKMS_IOCTL_VALIDATE_MODE && params_size == sizeof(NvKmsValidateModeParams)) {
        auto &params = *static_cast<NvKmsValidateModeParams *>(params_address);
        auto &r = params.request;
        const auto display = nvDpyIdToNvU32(r.dpyId);
        const auto *mode = outputMode(popen, display, r.mode.timings);
        if (mode && mode->preferRgb) {
            r.modeValidation.overrides |= NVKMS_MODE_VALIDATION_NO_HDMI2_CHECK;
        }
        const auto *output = popen->output(display);
        const bool reusable = output &&
                              output->active.cacheable &&
                              !r.pInfoString &&
                              !r.infoStringSize &&
                              popen->flips.queued == popen->flips.dequeued;
        return popen->preflight.validate(params, reusable, submit);
    }
    const bool keepPreflight = cmd == NVKMS_IOCTL_QUERY_DPY_DYNAMIC_DATA ||
                               cmd == NVKMS_IOCTL_VALIDATE_MODE_INDEX ||
                               cmd == NVKMS_IOCTL_FLIP ||
                               cmd == NVKMS_IOCTL_REGISTER_SURFACE ||
                               cmd == NVKMS_IOCTL_UNREGISTER_SURFACE ||
                               cmd == NVKMS_IOCTL_GET_NEXT_EVENT;
    if (!keepPreflight) {
        popen->preflight.invalidate();
    }
    if (cmd == NVKMS_IOCTL_SET_MODE && params_size == sizeof(NvKmsSetModeParams)) {
        configureOutputModes(popen, static_cast<NvKmsSetModeParams *>(params_address)->request);
    }
    NvBool ok = submit();
    if (ok && cmd == NVKMS_IOCTL_ALLOC_DEVICE && params_size == sizeof(NvKmsAllocDeviceParams)) {
        const auto &reply = static_cast<const NvKmsAllocDeviceParams *>(params_address)->reply;
        popen->supportsFlipSynchronizedInfoframes =
            reply.status == NVKMS_ALLOC_DEVICE_STATUS_SUCCESS && reply.supportsFlipSynchronizedInfoframes;
    }
    if (ok && cmd == NVKMS_IOCTL_VALIDATE_MODE_INDEX && params_size == sizeof(NvKmsValidateModeIndexParams)) {
        auto &p = *static_cast<NvKmsValidateModeIndexParams *>(params_address);
        if (!p.reply.end && p.reply.yuv420Mode != NV_YUV420_MODE_NONE) {
            const auto *output = popen->output(nvDpyIdToNvU32(p.request.dpyId));
            const auto *mode = output ? output->enumerating().find(p.reply.mode.timings) : nullptr;
            if (mode && mode->preferRgb) {
                p.request.modeValidation.overrides |= NVKMS_MODE_VALIDATION_NO_HDMI2_CHECK;
                ok = submit();
            }
        }
        if (ok && !p.reply.end && p.reply.mode.timings.pixelClockHz > UINT32_MAX) {
            p.reply.valid = NV_FALSE;
#ifdef DEBUG
            NVRM_DBG("Mode index %u exceeds KAPI clock width: %llu Hz",
                     p.request.modeIndex,
                     static_cast<unsigned long long>(p.reply.mode.timings.pixelClockHz));
#endif
        }
        if (ok && !p.reply.end && p.reply.valid && p.reply.yuv420Mode != NV_YUV420_MODE_NONE) {
            if (auto *output = popen->output(nvDpyIdToNvU32(p.request.dpyId))) {
                output->enumerating().validated420 = true;
            }
        }
    }
    if (ok && cmd == NVKMS_IOCTL_QUERY_DPY_DYNAMIC_DATA && params_size == sizeof(NvKmsQueryDpyDynamicDataParams)) {
        recordNvkmsOutput(popen, *static_cast<const NvKmsQueryDpyDynamicDataParams *>(params_address));
    }
    if (ok && cmd == NVKMS_IOCTL_QUERY_DISP && params_size == sizeof(NvKmsQueryDispParams)) {
        const auto &reply = static_cast<const NvKmsQueryDispParams *>(params_address)->reply;
        popen->bootDisplays = nvDpyIdListToNvU32(reply.bootDpys);
    }
    if (cmd == NVKMS_IOCTL_SET_MODE && params_size == sizeof(NvKmsSetModeParams)) {
        const auto &p = *static_cast<const NvKmsSetModeParams *>(params_address);
        if (ok) {
            recordNvkmsHeadRouting(popen, p);
        }
#ifdef DEBUG
        if (p.request.commit && (!ok || p.reply.status != NVKMS_SET_MODE_STATUS_SUCCESS)) {
            for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
                if (p.request.disp[0].requestedHeadsBitMask & (1U << h)) {
                    NVRM_DBG("head[%u] modeset rejected: status=%u headStatus=%u",
                             h,
                             p.reply.status,
                             p.reply.disp[0].head[h].status);
                }
            }
        }
#endif
    }
    if (ok &&
        cmd == NVKMS_IOCTL_GET_NEXT_EVENT &&
        params_size == sizeof(NvKmsGetNextEventParams) &&
        static_cast<NvKmsGetNextEventParams *>(params_address)->reply.valid) {
        const auto &ev = static_cast<const NvKmsGetNextEventParams *>(params_address)->reply;
        if (ev.event.eventType != NVKMS_EVENT_TYPE_FLIP_OCCURRED) {
            popen->preflight.invalidate();
        }
        ++popen->flips.dequeued;
    }
    return ok;
}

NvBool nvkms_ioctl_from_kapi_try_pmlock(struct nvkms_per_open *popen,
                                        NvU32 cmd,
                                        void *params_address,
                                        const size_t params_size) {
    return nvkms_ioctl_from_kapi(popen, cmd, params_address, params_size);
}

// Suspend drains KAPI device references while holding the PM transition lock.
// Taking it here would block the callers that suspend is waiting for.
void nvkms_lock_pm_from_kapi(void) {}
void nvkms_unlock_pm_from_kapi(void) {}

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
