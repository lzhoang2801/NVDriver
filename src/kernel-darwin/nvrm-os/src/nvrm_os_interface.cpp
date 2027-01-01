//
// nvrm_os_interface.cpp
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
#include <libkern/version.h>
#include <libkern/locks.h>
#include <libkern/sysctl.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <kern/clock.h>
#include <kern/locks.h>
#include <kern/task.h>
#include <kern/thread.h>
#include <kern/thread_call.h>
#include <kern/sched_prim.h>
#include <machine/machine_routines.h>
#include <pexpert/pexpert.h>
#include <sys/proc.h>
#include <sys/kauth.h>
#include <sys/random.h>

#include "NVRMOpen/NVRMOpenInternal.hpp"

extern "C" {
#include <os-interface.h>
#include <nv-reg.h>
#include <nv-dev-printf.h>
extern NvBool NV_API_CALL rm_disable_iomap_wc(void);
}

extern "C" {
extern int cpu_number(void);
extern int real_ncpus;
}

extern "C" {

NvU64 os_page_size = 4096ULL;
NvU64 os_max_page_size = 4096ULL;
NvU64 os_page_mask = ~(4096ULL - 1ULL);
NvU8 os_page_shift = 12;
NvBool os_cc_enabled = NV_FALSE;
NvBool os_cc_sev_snp_enabled = NV_FALSE;
NvBool os_cc_sme_enabled = NV_FALSE;
NvBool os_cc_snp_vtom_enabled = NV_FALSE;
NvBool os_cc_tdx_enabled = NV_FALSE;
NvBool os_tdisp_enabled = NV_FALSE;
NvBool os_dma_buf_enabled = NV_FALSE;
NvBool os_imex_channel_is_supported = NV_FALSE;

nv_cap_t *nvidia_caps_root = nullptr;
}

// IOMalloc/IOFree require the allocation size on free, so prepend a size header.
struct NVRMAllocHeader {
    uint64_t magic;
    uint64_t totalSize;
};

static constexpr uint64_t kNVRMAllocMagic = 0x4E56524D414C4C4FULL;

struct NVRMSemaphore {
    IOSimpleLock *lock;
    int32_t count;
    int32_t waiters;
};

struct os_wait_queue {
    IOSimpleLock *lock;
    bool signaled;
    int32_t waiters;
};

struct nv_nano_timer {
    nv_state_t *nv;
    void *pTmrEvent;
    thread_call_t call;
    IOLock *lock;
    uintptr_t generation;
    SInt32 refs;
};

static constexpr uint32_t kWorkQueueCapacity = 256U;
static constexpr uint32_t kPcieCrs = 0xFFFF0001U;

struct os_work_queue {
    IOSimpleLock *lock;
    thread_call_t drainCall;
    void *ring[kWorkQueueCapacity];
    uint32_t activeTimers;
    uint32_t head;
    uint32_t tail;
    uint32_t count;
    bool draining;
    SInt32 unloadFlushes;
    bool closing;
    bool paused;
};

static inline bool nvrmCanSleep() { return (!ml_at_interrupt_context() && ml_get_interrupts_enabled()); }

static void nvrmNanoTimerFailed(nv_state_t *nv) {
    auto *adapter = nv ? static_cast<NVRMOpenAdapter *>(nv->os_state) : nullptr;
    if (!adapter || __atomic_exchange_n(&adapter->nanoTimerFailed, true, __ATOMIC_ACQ_REL))
        return;
    // A lost RM holdoff callback may leave Idle without another vote change.
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    if (power.enabled && !power.disabled && !power.stopping && !thread_call_enter(power.timer))
        ++power.calls;
}

static void nvrmNanoTimerTrampoline(thread_call_param_t p0, thread_call_param_t p1) {
    auto *timer = static_cast<nv_nano_timer *>(p0);
    NVScopedLock guard(timer->lock);
    if (timer->generation == reinterpret_cast<uintptr_t>(p1) && timer->nv->queue) {
        auto *queue = timer->nv->queue;
        // RM reads adapter state before enqueueing. Keep it alive across that gap.
        auto state = IOSimpleLockLockDisableInterrupt(queue->lock);
        const bool admitted = !queue->closing && !queue->paused;
        if (admitted)
            ++queue->activeTimers;
        IOSimpleLockUnlockEnableInterrupt(queue->lock, state);
        if (admitted) {
            if (rm_run_nano_timer_callback(nullptr, timer->nv, timer->pTmrEvent) != NV_OK)
                nvrmNanoTimerFailed(timer->nv);
            state = IOSimpleLockLockDisableInterrupt(queue->lock);
            --queue->activeTimers;
            IOSimpleLockUnlockEnableInterrupt(queue->lock, state);
        }
    }
    if (--timer->refs == 1)
        IOLockWakeup(timer->lock, &timer->refs, true);
}

static void nvrmWorkQueueDrain(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p1;
    auto *queue = static_cast<os_work_queue *>(p0);
    if (queue == nullptr || queue->lock == nullptr) {
        return;
    }

    for (;;) {
        void *data;
        const IOInterruptState state = IOSimpleLockLockDisableInterrupt(queue->lock);
        if (queue->count > 0) {
            data = queue->ring[queue->head];
            queue->head = (queue->head + 1U) % kWorkQueueCapacity;
            queue->count--;
        } else {
            queue->draining = false;
            IOSimpleLockUnlockEnableInterrupt(queue->lock, state);
            return;
        }
        IOSimpleLockUnlockEnableInterrupt(queue->lock, state);

        rm_execute_work_item(nullptr, data);
    }
}

namespace NVRMOpenRegistry {

bool waitPciIdentity(IOPCIDevice *pci, uint32_t expected) {
    constexpr uint32_t kConfigTimeoutMs = 1000;
    for (uint32_t elapsed = 0;; ++elapsed) {
        const auto id = pci->configRead32(kIOPCIConfigVendorID);
        if (id != 0 && id != UINT32_MAX && id != kPcieCrs)
            return id == expected;
        if (elapsed == kConfigTimeoutMs)
            return false;
        if (nvrmCanSleep())
            IOSleep(1);
        else
            IODelay(kMillisecondScale / kMicrosecondScale);
    }
}

bool pciInD0(IOPCIDevice *pci) {
    UInt8 capability = 0;
    if (!pci->findPCICapability(kIOPCIPowerManagementCapability, &capability) ||
        !capability ||
        capability > UINT8_MAX - sizeof(uint32_t))
        return false;
    const auto pmcsr = pci->configRead16(capability + sizeof(uint32_t));
    return pmcsr != UINT16_MAX && (pmcsr & kPCIPMCSPowerStateMask) == kPCIPMCSPowerStateD0;
}

os_work_queue *allocWorkQueue() {
    auto *q = static_cast<os_work_queue *>(IOMallocZero(sizeof(os_work_queue)));
    if (q == nullptr) {
        return nullptr;
    }
    q->lock = IOSimpleLockAlloc();
    q->drainCall = thread_call_allocate(nvrmWorkQueueDrain, q);
    if (q->lock == nullptr || q->drainCall == nullptr) {
        if (q->drainCall != nullptr) {
            thread_call_free(q->drainCall);
        }
        if (q->lock != nullptr) {
            IOSimpleLockFree(q->lock);
        }
        IOFree(q, sizeof(os_work_queue));
        return nullptr;
    }
    return q;
}

void pauseWorkQueue(os_work_queue *queue, bool pause) {
    const auto state = IOSimpleLockLockDisableInterrupt(queue->lock);
    queue->paused = pause;
    IOSimpleLockUnlockEnableInterrupt(queue->lock, state);
}

void closeWorkQueue(os_work_queue *queue) {
    if (queue == nullptr) {
        return;
    }
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(queue->lock);
    queue->closing = true;
    IOSimpleLockUnlockEnableInterrupt(queue->lock, state);
    os_flush_work_queue(queue, NV_TRUE);
}

void freeWorkQueue(os_work_queue *queue) {
    if (!queue) {
        return;
    }
    if (queue->drainCall != nullptr) {
        thread_call_cancel(queue->drainCall);
        thread_call_free(queue->drainCall);
    }
    if (queue->lock != nullptr) {
        IOSimpleLockFree(queue->lock);
    }
    IOFree(queue, sizeof(os_work_queue));
}

}

static NVRMKernelMapping *gKernelMapHead = nullptr;
static uint32_t gDbgLevel = NV_DBG_ERRORS;

// RM closes the file synchronously during restore. pmTransitionLock serializes restores across GPUs.
static bool gFbsrReadbackComplete;

NV_STATUS NVRMOpenRegistry::restorePower(NVRMOpenAdapter *adapter) {
    gFbsrReadbackComplete = false;
    const auto status = rm_power_management(nullptr, &adapter->nv, NV_PM_ACTION_RESUME);
    adapter->vramPreserved = status == NV_OK && adapter->nv.preserve_vidmem_allocations && gFbsrReadbackComplete;
    return status;
}

extern "C" {

NV_STATUS NV_API_CALL os_alloc_mem(void **address, NvU64 size) {
    if (address == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    *address = nullptr;
    if (size == 0) {
        return NV_OK;
    }

    const uint64_t total = sizeof(NVRMAllocHeader) + size;
    if (total < size) {
        return NV_ERR_NO_MEMORY;
    }

    auto *hdr = static_cast<NVRMAllocHeader *>(IOMalloc(static_cast<vm_size_t>(total)));
    if (hdr == nullptr) {
        return NV_ERR_NO_MEMORY;
    }
    hdr->magic = kNVRMAllocMagic;
    hdr->totalSize = total;
    *address = hdr + 1;
    return NV_OK;
}

void NV_API_CALL os_free_mem(void *address) {
    if (address == nullptr) {
        return;
    }
    auto *hdr = static_cast<NVRMAllocHeader *>(address) - 1;
    if (hdr->magic != kNVRMAllocMagic) {
        NVRM_LOG("os_free_mem: corrupted magic");
        return;
    }
    const uint64_t total = hdr->totalSize;
    hdr->magic = 0;
    IOFree(hdr, static_cast<vm_size_t>(total));
}

NV_STATUS NV_API_CALL os_get_system_time(NvU32 *seconds, NvU32 *useconds) {
    clock_sec_t secs = 0;
    clock_usec_t usecs = 0;
    clock_get_calendar_microtime(&secs, &usecs);
    if (seconds != nullptr) {
        *seconds = static_cast<NvU32>(secs);
    }
    if (useconds != nullptr) {
        *useconds = static_cast<NvU32>(usecs);
    }
    return NV_OK;
}

NvU64 NV_API_CALL os_get_monotonic_time_ns(void) {
    uint64_t uptime = 0;
    uint64_t ns = 0;
    clock_get_uptime(&uptime);
    absolutetime_to_nanoseconds(uptime, &ns);
    return ns;
}

NvU64 NV_API_CALL os_get_monotonic_time_ns_hr(void) { return os_get_monotonic_time_ns(); }

NvU64 NV_API_CALL os_get_monotonic_tick_resolution_ns(void) { return 1000ULL; }

NV_STATUS NV_API_CALL os_delay(NvU32 milliSeconds) {
    if (!nvrmCanSleep()) {
        IODelay(milliSeconds * 1000U);
    } else {
        IOSleep(milliSeconds);
    }
    return NV_OK;
}

NV_STATUS NV_API_CALL os_delay_us(NvU32 microSeconds) {
    if (microSeconds >= 2000U && nvrmCanSleep()) {
        IOSleep(microSeconds / 1000U);
        const uint32_t rem = microSeconds % 1000U;
        if (rem > 0) {
            IODelay(rem);
        }
    } else {
        IODelay(microSeconds);
    }
    return NV_OK;
}

NvU64 NV_API_CALL os_get_cpu_frequency(void) {
    if (gPEClockFrequencyInfo.cpu_frequency_hz != 0) {
        return gPEClockFrequencyInfo.cpu_frequency_hz;
    }
    return 3000000000ULL;
}

NvU32 NV_API_CALL os_get_current_process(void) { return static_cast<NvU32>(proc_selfpid()); }

void NV_API_CALL os_get_current_process_name(char *buf, NvU32 len) {
    if (buf == nullptr || len == 0) {
        return;
    }
    proc_selfname(buf, static_cast<int>(len));
}

NV_STATUS NV_API_CALL os_get_current_thread(NvU64 *threadId) {
    if (threadId == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    *threadId = thread_tid(current_thread());
    return NV_OK;
}

NvU32 NV_API_CALL os_get_current_process_flags(void) {
    return (proc_selfpid() == 0) ? OS_CURRENT_PROCESS_FLAG_KERNEL_THREAD : OS_CURRENT_PROCESS_FLAG_NONE;
}

NvBool NV_API_CALL os_is_administrator(void) { return (kauth_cred_getuid(kauth_cred_get()) == 0) ? NV_TRUE : NV_FALSE; }

NvBool NV_API_CALL os_check_access(RsAccessRight accessRight) {
    const NvBool admin = os_is_administrator();
    if (admin || accessRight != RS_ACCESS_NICE) {
        return admin;
    }
    auto *entitlement =
        IOUserClient::copyClientEntitlement(current_task(), "com.apple.private.allow-explicit-graphics-priority");
    const bool allowed = entitlement == kOSBooleanTrue;
    OSSafeReleaseNULL(entitlement);
    return allowed ? NV_TRUE : NV_FALSE;
}

NV_STATUS NV_API_CALL os_get_euid(NvU32 *pSecToken) {
    if (pSecToken == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    *pSecToken = static_cast<NvU32>(kauth_cred_getuid(kauth_cred_get()));
    return NV_OK;
}

NV_STATUS NV_API_CALL os_get_random_bytes(NvU8 *bytes, NvU16 numBytes) {
    if (bytes == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    read_random(bytes, static_cast<u_int>(numBytes));
    return NV_OK;
}

NvU32 NV_API_CALL os_get_cpu_count(void) { return (real_ncpus > 0) ? static_cast<NvU32>(real_ncpus) : 1U; }

NvU32 NV_API_CALL os_get_cpu_number(void) {
    const int n = cpu_number();
    return (n >= 0) ? static_cast<NvU32>(n) : 0U;
}

NvBool NV_API_CALL os_is_isr(void) { return ml_at_interrupt_context() ? NV_TRUE : NV_FALSE; }

NvBool NV_API_CALL os_semaphore_may_sleep(void) { return nvrmCanSleep() ? NV_TRUE : NV_FALSE; }

NV_STATUS NV_API_CALL os_schedule(void) {
    if (!nvrmCanSleep()) {
        IODelay(1);
    } else {
        IOSleep(1);
    }
    return NV_OK;
}

char *NV_API_CALL os_string_copy(char *dst, const char *src) {
    if (dst == nullptr || src == nullptr) {
        return dst;
    }
    const size_t len = strlen(src);
    memcpy(dst, src, len + 1);
    return dst;
}

NvU32 NV_API_CALL os_string_length(const char *str) { return static_cast<NvU32>(strlen(str)); }

NvU32 NV_API_CALL os_strtoul(const char *str, char **endp, NvU32 base) {
    return static_cast<NvU32>(strtoul(str, endp, static_cast<int>(base)));
}

NvS32 NV_API_CALL os_string_compare(const char *str1, const char *str2) {
    return static_cast<NvS32>(strcmp(str1, str2));
}

NvS32 NV_API_CALL os_snprintf(char *buf, NvU32 size, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    const int n = vsnprintf(buf, static_cast<size_t>(size), fmt, args);
    va_end(args);
    return static_cast<NvS32>(n);
}

void *NV_API_CALL os_mem_copy(void *dst, const void *src, NvU32 length) {
    return memcpy(dst, src, static_cast<size_t>(length));
}

NV_STATUS NV_API_CALL os_memcpy_from_user(void *to, const void *from, NvU32 n) {
    if (to == nullptr || from == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    return (copyin(CAST_USER_ADDR_T(from), to, static_cast<size_t>(n)) == 0) ? NV_OK : NV_ERR_INVALID_ADDRESS;
}

NV_STATUS NV_API_CALL os_memcpy_to_user(void *to, const void *from, NvU32 n) {
    if (to == nullptr || from == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    return (copyout(from, CAST_USER_ADDR_T(to), static_cast<size_t>(n)) == 0) ? NV_OK : NV_ERR_INVALID_ADDRESS;
}

void *NV_API_CALL os_mem_set(void *dst, NvU8 c, NvU32 length) {
    return memset(dst, static_cast<int>(c), static_cast<size_t>(length));
}

NvS32 NV_API_CALL os_mem_cmp(const NvU8 *buf0, const NvU8 *buf1, NvU32 length) {
    return static_cast<NvS32>(memcmp(buf0, buf1, static_cast<size_t>(length)));
}

void NV_API_CALL out_string(const char *str) {
    if (str != nullptr) {
        IOLog("%s", str);
    }
}

int NV_API_CALL nv_vprintf(NvU32 debuglevel, const char *printf_format, va_list arglist) {
    if (printf_format == nullptr) {
        return 0;
    }
    if (debuglevel < gDbgLevel && !NVRMOpenRegistry::gDebugLogging) {
        return 0;
    }
    char buf[512];
    const int n = vsnprintf(buf, sizeof(buf), printf_format, arglist);
    IOLog("%s", buf);
    return n;
}

int NV_API_CALL nv_printf(NvU32 debuglevel, const char *printf_format, ...) {
    va_list args;
    va_start(args, printf_format);
    const int n = nv_vprintf(debuglevel, printf_format, args);
    va_end(args);
    return n;
}

void NV_API_CALL os_log_error(const char *fmt, va_list ap) { nv_vprintf(NV_DBG_ERRORS, fmt, ap); }

void NV_API_CALL os_dbg_init(void) {}
void NV_API_CALL os_dbg_breakpoint(void) {}
void NV_API_CALL os_dbg_set_level(NvU32 new_level) { gDbgLevel = new_level; }

void NV_API_CALL os_dump_stack(void) {
#ifdef DEBUG
    if (!NVRMOpenRegistry::gDebugLogging) {
        return;
    }
    void *frames[16] {};
    const unsigned int count = OSBacktrace(frames, 16);
    NVRM_LOG("Backtrace (%u frames):", count);
    for (unsigned int i = 0; i < count; ++i) {
        IOLog("  [%u] %p\n", i, frames[i]);
    }
#endif
}

void NV_API_CALL os_bug_check(NvU32 bugCode, const char *bugCodeStr) {
    panic("NVRMOpen fatal error 0x%x: %s", bugCode, bugCodeStr != nullptr ? bugCodeStr : "(none)");
}

NV_STATUS NV_API_CALL os_alloc_spinlock(void **ppSpinlock) {
    if (ppSpinlock == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    IOSimpleLock *lock = IOSimpleLockAlloc();
    if (lock == nullptr) {
        *ppSpinlock = nullptr;
        return NV_ERR_NO_MEMORY;
    }
    *ppSpinlock = lock;
    return NV_OK;
}

void NV_API_CALL os_free_spinlock(void *pSpinlock) {
    if (pSpinlock != nullptr) {
        IOSimpleLockFree(static_cast<IOSimpleLock *>(pSpinlock));
    }
}

NvU64 NV_API_CALL os_acquire_spinlock(void *pSpinlock) {
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(static_cast<IOSimpleLock *>(pSpinlock));
    return static_cast<NvU64>(state);
}

void NV_API_CALL os_release_spinlock(void *pSpinlock, NvU64 oldIrql) {
    IOSimpleLockUnlockEnableInterrupt(static_cast<IOSimpleLock *>(pSpinlock), static_cast<IOInterruptState>(oldIrql));
}

NV_STATUS NV_API_CALL os_alloc_mutex(void **ppMutex) {
    if (ppMutex == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    IOLock *lock = IOLockAlloc();
    if (lock == nullptr) {
        *ppMutex = nullptr;
        return NV_ERR_NO_MEMORY;
    }
    *ppMutex = lock;
    return NV_OK;
}

void NV_API_CALL os_free_mutex(void *pMutex) {
    if (pMutex != nullptr) {
        IOLockFree(static_cast<IOLock *>(pMutex));
    }
}

NV_STATUS NV_API_CALL os_acquire_mutex(void *pMutex) {
    if (pMutex == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    IOLockLock(static_cast<IOLock *>(pMutex));
    return NV_OK;
}

NV_STATUS NV_API_CALL os_cond_acquire_mutex(void *pMutex) {
    if (pMutex == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if (!nvrmCanSleep()) {
        return NV_ERR_INVALID_REQUEST;
    }
    return IOLockTryLock(static_cast<IOLock *>(pMutex)) ? NV_OK : NV_ERR_TIMEOUT_RETRY;
}

void NV_API_CALL os_release_mutex(void *pMutex) {
    if (pMutex != nullptr) {
        IOLockUnlock(static_cast<IOLock *>(pMutex));
    }
}

void *NV_API_CALL os_alloc_semaphore(NvU32 initialValue) {
    auto *sem = static_cast<NVRMSemaphore *>(IOMalloc(sizeof(NVRMSemaphore)));
    if (sem == nullptr) {
        return nullptr;
    }
    sem->lock = IOSimpleLockAlloc();
    if (sem->lock == nullptr) {
        IOFree(sem, sizeof(NVRMSemaphore));
        return nullptr;
    }
    sem->count = static_cast<int32_t>(initialValue);
    sem->waiters = 0;
    return sem;
}

void NV_API_CALL os_free_semaphore(void *pSema) {
    auto *sem = static_cast<NVRMSemaphore *>(pSema);
    if (sem == nullptr) {
        return;
    }
    if (sem->lock != nullptr) {
        IOSimpleLockFree(sem->lock);
    }
    IOFree(sem, sizeof(NVRMSemaphore));
}

NV_STATUS NV_API_CALL os_acquire_semaphore(void *pSema) {
    auto *sem = static_cast<NVRMSemaphore *>(pSema);
    if (sem == nullptr || sem->lock == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if (!nvrmCanSleep()) {
        return NV_ERR_INVALID_REQUEST;
    }
    for (;;) {
        const IOInterruptState state = IOSimpleLockLockDisableInterrupt(sem->lock);
        if (sem->count > 0) {
            sem->count--;
            IOSimpleLockUnlockEnableInterrupt(sem->lock, state);
            return NV_OK;
        }
        sem->waiters++;
        assert_wait(&sem->count, THREAD_UNINT);
        IOSimpleLockUnlockEnableInterrupt(sem->lock, state);
        thread_block(THREAD_CONTINUE_NULL);
        const IOInterruptState s2 = IOSimpleLockLockDisableInterrupt(sem->lock);
        sem->waiters--;
        IOSimpleLockUnlockEnableInterrupt(sem->lock, s2);
    }
}

NV_STATUS NV_API_CALL os_cond_acquire_semaphore(void *pSema) {
    auto *sem = static_cast<NVRMSemaphore *>(pSema);
    if (sem == nullptr || sem->lock == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    // The primary ISR cannot take a sleeping mutex.
    NV_STATUS st = NV_ERR_TIMEOUT_RETRY;
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(sem->lock);
    if (sem->count > 0) {
        sem->count--;
        st = NV_OK;
    }
    IOSimpleLockUnlockEnableInterrupt(sem->lock, state);
    return st;
}

NV_STATUS NV_API_CALL os_release_semaphore(void *pSema) {
    auto *sem = static_cast<NVRMSemaphore *>(pSema);
    if (sem == nullptr || sem->lock == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(sem->lock);
    sem->count++;
    const bool wake = (sem->waiters > 0);
    IOSimpleLockUnlockEnableInterrupt(sem->lock, state);
    if (wake) {
        thread_wakeup_one(&sem->count);
    }
    return NV_OK;
}

void *NV_API_CALL os_alloc_rwlock(void) { return IORWLockAlloc(); }

void NV_API_CALL os_free_rwlock(void *pRwLock) {
    if (pRwLock != nullptr) {
        IORWLockFree(static_cast<IORWLock *>(pRwLock));
    }
}

NV_STATUS NV_API_CALL os_acquire_rwlock_read(void *pRwLock) {
    if (pRwLock == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    IORWLockRead(static_cast<IORWLock *>(pRwLock));
    return NV_OK;
}

NV_STATUS NV_API_CALL os_acquire_rwlock_write(void *pRwLock) {
    if (pRwLock == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    IORWLockWrite(static_cast<IORWLock *>(pRwLock));
    return NV_OK;
}

NV_STATUS NV_API_CALL os_cond_acquire_rwlock_read(void *pRwLock) {
    if (pRwLock == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    lck_rw_t *machLock = IORWLockGetMachLock(static_cast<IORWLock *>(pRwLock));
    return lck_rw_try_lock(machLock, LCK_RW_TYPE_SHARED) ? NV_OK : NV_ERR_TIMEOUT_RETRY;
}

NV_STATUS NV_API_CALL os_cond_acquire_rwlock_write(void *pRwLock) {
    if (pRwLock == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    lck_rw_t *machLock = IORWLockGetMachLock(static_cast<IORWLock *>(pRwLock));
    return lck_rw_try_lock(machLock, LCK_RW_TYPE_EXCLUSIVE) ? NV_OK : NV_ERR_TIMEOUT_RETRY;
}

void NV_API_CALL os_release_rwlock_read(void *pRwLock) {
    if (pRwLock != nullptr) {
        IORWLockUnlock(static_cast<IORWLock *>(pRwLock));
    }
}

void NV_API_CALL os_release_rwlock_write(void *pRwLock) {
    if (pRwLock != nullptr) {
        IORWLockUnlock(static_cast<IORWLock *>(pRwLock));
    }
}

NV_STATUS NV_API_CALL os_alloc_wait_queue(os_wait_queue **wq) {
    if (wq == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    auto *q = static_cast<os_wait_queue *>(IOMalloc(sizeof(os_wait_queue)));
    if (q == nullptr) {
        *wq = nullptr;
        return NV_ERR_NO_MEMORY;
    }
    q->lock = IOSimpleLockAlloc();
    if (q->lock == nullptr) {
        IOFree(q, sizeof(os_wait_queue));
        *wq = nullptr;
        return NV_ERR_NO_MEMORY;
    }
    q->signaled = false;
    q->waiters = 0;
    *wq = q;
    return NV_OK;
}

void NV_API_CALL os_free_wait_queue(os_wait_queue *wq) {
    if (wq == nullptr) {
        return;
    }
    if (wq->lock != nullptr) {
        IOSimpleLockFree(wq->lock);
    }
    IOFree(wq, sizeof(os_wait_queue));
}

void NV_API_CALL os_wait_uninterruptible(os_wait_queue *wq) {
    if (wq == nullptr || wq->lock == nullptr || !nvrmCanSleep()) {
        return;
    }
    for (;;) {
        const IOInterruptState state = IOSimpleLockLockDisableInterrupt(wq->lock);
        if (wq->signaled) {
            wq->signaled = false;
            IOSimpleLockUnlockEnableInterrupt(wq->lock, state);
            return;
        }
        wq->waiters++;
        assert_wait(&wq->signaled, THREAD_UNINT);
        IOSimpleLockUnlockEnableInterrupt(wq->lock, state);
        thread_block(THREAD_CONTINUE_NULL);
        const IOInterruptState s2 = IOSimpleLockLockDisableInterrupt(wq->lock);
        wq->waiters--;
        IOSimpleLockUnlockEnableInterrupt(wq->lock, s2);
    }
}

void NV_API_CALL os_wait_interruptible(os_wait_queue *wq) {
    if (wq == nullptr || wq->lock == nullptr || !nvrmCanSleep()) {
        return;
    }
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(wq->lock);
    if (!wq->signaled) {
        wq->waiters++;
        assert_wait(&wq->signaled, THREAD_ABORTSAFE);
        IOSimpleLockUnlockEnableInterrupt(wq->lock, state);
        thread_block(THREAD_CONTINUE_NULL);
        const IOInterruptState s2 = IOSimpleLockLockDisableInterrupt(wq->lock);
        wq->waiters--;
        wq->signaled = false;
        IOSimpleLockUnlockEnableInterrupt(wq->lock, s2);
        return;
    }
    wq->signaled = false;
    IOSimpleLockUnlockEnableInterrupt(wq->lock, state);
}

void NV_API_CALL os_wake_up(os_wait_queue *wq) {
    if (wq == nullptr || wq->lock == nullptr) {
        return;
    }
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(wq->lock);
    wq->signaled = true;
    const bool wake = (wq->waiters > 0);
    IOSimpleLockUnlockEnableInterrupt(wq->lock, state);
    if (wake) {
        thread_wakeup(&wq->signaled);
    }
}

void NV_API_CALL nv_create_nano_timer(nv_state_t *nv, void *pTmrEvent, nv_nano_timer_t **ppTimer) {
    if (ppTimer == nullptr) {
        return;
    }
    auto *timer = static_cast<nv_nano_timer_t *>(IOMalloc(sizeof(nv_nano_timer_t)));
    if (timer == nullptr) {
        nvrmNanoTimerFailed(nv);
        *ppTimer = nullptr;
        return;
    }
    timer->nv = nv;
    timer->pTmrEvent = pTmrEvent;
    timer->refs = 1;
    timer->generation = 0;
    timer->lock = IOLockAlloc();
    timer->call = timer->lock ? thread_call_allocate(nvrmNanoTimerTrampoline, timer) : nullptr;
    if (timer->call == nullptr) {
        if (timer->lock) {
            IOLockFree(timer->lock);
        }
        IOFree(timer, sizeof(nv_nano_timer_t));
        nvrmNanoTimerFailed(nv);
        *ppTimer = nullptr;
        return;
    }
    *ppTimer = timer;
}

void NV_API_CALL nv_start_nano_timer(nv_state_t *nv, nv_nano_timer_t *timer, NvU64 timens) {
    (void)nv;
    if (timer == nullptr || timer->call == nullptr) {
        return;
    }
    uint64_t now = 0;
    uint64_t deltaAbs = 0;
    clock_get_uptime(&now);
    nanoseconds_to_absolutetime(timens, &deltaAbs);
    NVScopedLock guard(timer->lock);
    // A replacement inherits the pending call's reference. A dispatched call releases its own.
    auto generation = reinterpret_cast<thread_call_param_t>(++timer->generation);
    if (!thread_call_enter1_delayed(timer->call, generation, now + deltaAbs)) {
        ++timer->refs;
    }
}

void NV_API_CALL nv_cancel_nano_timer(nv_state_t *nv, nv_nano_timer_t *timer) {
    (void)nv;
    if (timer) {
        NVScopedLock guard(timer->lock);
        ++timer->generation;
        if (thread_call_cancel(timer->call))
            --timer->refs;
        // A dequeued thread call may still be waiting to acquire the timer lock.
        while (timer->refs > 1)
            IOLockSleep(timer->lock, &timer->refs, THREAD_UNINT);
    }
}

void NV_API_CALL nv_destroy_nano_timer(nv_state_t *nv, nv_nano_timer_t *timer) {
    if (timer == nullptr) {
        return;
    }
    nv_cancel_nano_timer(nv, timer);
    thread_call_free(timer->call);
    IOLockFree(timer->lock);
    IOFree(timer, sizeof(*timer));
}

NV_STATUS NV_API_CALL os_queue_work_item(struct os_work_queue *queue, void *pData) {
    if (!queue)
        queue = NVRMOpenRegistry::getControlState()->queue;
    if (!pData || queue == nullptr || queue->lock == nullptr || queue->drainCall == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    bool needKick = false;
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(queue->lock);
    if (queue->closing || queue->paused || queue->count >= kWorkQueueCapacity) {
        IOSimpleLockUnlockEnableInterrupt(queue->lock, state);
        return NV_ERR_INSUFFICIENT_RESOURCES;
    }
    queue->ring[queue->tail] = pData;
    queue->tail = (queue->tail + 1U) % kWorkQueueCapacity;
    queue->count++;
    if (!queue->draining) {
        queue->draining = true;
        needKick = true;
    }
    IOSimpleLockUnlockEnableInterrupt(queue->lock, state);

    if (needKick) {
        thread_call_enter(queue->drainCall);
    }
    return NV_OK;
}

NV_STATUS NV_API_CALL os_flush_work_queue(struct os_work_queue *queue, NvBool is_unload) {
    if (!queue)
        queue = NVRMOpenRegistry::getControlState()->queue;
    if (queue == nullptr || queue->lock == nullptr) {
        return NV_OK;
    }
    if (is_unload) {
        __atomic_add_fetch(&queue->unloadFlushes, 1, __ATOMIC_ACQ_REL);
    }
    NV_STATUS status = NV_OK;
    constexpr uint32_t kDrainWarningMs = 5000;
    uint32_t waitedMs = 0;
    for (;;) {
        const IOInterruptState state = IOSimpleLockLockDisableInterrupt(queue->lock);
        const bool busy = queue->count || queue->draining || queue->activeTimers;
        const bool closing = queue->closing;
        IOSimpleLockUnlockEnableInterrupt(queue->lock, state);
        if (!busy) {
            break;
        }
        if (++waitedMs == kDrainWarningMs) {
            NVRM_LOG("RM work queue still active after five seconds");
            if (!closing && (!is_unload || !nvrmCanSleep())) {
                status = NV_ERR_TIMEOUT_RETRY;
                break;
            }
        }
        if (!nvrmCanSleep()) {
            IODelay(1000);
        } else {
            IOSleep(1);
        }
    }
    if (is_unload) {
        __atomic_sub_fetch(&queue->unloadFlushes, 1, __ATOMIC_ACQ_REL);
    }
    return status;
}

NvBool NV_API_CALL os_is_queue_flush_ongoing(struct os_work_queue *queue) {
    if (!queue)
        queue = NVRMOpenRegistry::getControlState()->queue;
    if (queue == nullptr) {
        return NV_FALSE;
    }
    return __atomic_load_n(&queue->unloadFlushes, __ATOMIC_ACQUIRE) ? NV_TRUE : NV_FALSE;
}

void *NV_API_CALL os_pci_init_handle(NvU32 domain, NvU8 bus, NvU8 slot, NvU8 function, NvU16 *vendor, NvU16 *device) {
    if (!nvrmCanSleep()) {
        return nullptr;
    }
    IOPCIDevice *pci = NVRMOpenRegistry::findPciDeviceByBDF(domain, bus, slot, function);
    if (pci == nullptr) {
        return nullptr;
    }
    if (vendor != nullptr) {
        *vendor = pci->configRead16(kIOPCIConfigVendorID);
    }
    if (device != nullptr) {
        *device = pci->configRead16(kIOPCIConfigDeviceID);
    }
    return pci;
}

NV_STATUS NV_API_CALL os_pci_read_byte(void *handle, NvU32 offset, NvU8 *pReturnValue) {
    auto *pci = static_cast<IOPCIDevice *>(handle);
    if (pci == nullptr || pReturnValue == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    *pReturnValue = pci->extendedConfigRead8(offset);
    return NV_OK;
}

NV_STATUS NV_API_CALL os_pci_read_word(void *handle, NvU32 offset, NvU16 *pReturnValue) {
    auto *pci = static_cast<IOPCIDevice *>(handle);
    if (pci == nullptr || pReturnValue == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    *pReturnValue = pci->extendedConfigRead16(offset);
    return NV_OK;
}

NV_STATUS NV_API_CALL os_pci_read_dword(void *handle, NvU32 offset, NvU32 *pReturnValue) {
    auto *pci = static_cast<IOPCIDevice *>(handle);
    if (pci == nullptr || pReturnValue == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    *pReturnValue = pci->extendedConfigRead32(offset);
    return NV_OK;
}

NV_STATUS NV_API_CALL os_pci_write_byte(void *handle, NvU32 offset, NvU8 value) {
    auto *pci = static_cast<IOPCIDevice *>(handle);
    if (pci == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    pci->extendedConfigWrite8(offset, value);
    return NV_OK;
}

NV_STATUS NV_API_CALL os_pci_write_word(void *handle, NvU32 offset, NvU16 value) {
    auto *pci = static_cast<IOPCIDevice *>(handle);
    if (pci == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    pci->extendedConfigWrite16(offset, value);
    return NV_OK;
}

NV_STATUS NV_API_CALL os_pci_write_dword(void *handle, NvU32 offset, NvU32 value) {
    auto *pci = static_cast<IOPCIDevice *>(handle);
    if (pci == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    pci->extendedConfigWrite32(offset, value);
    return NV_OK;
}

NvBool NV_API_CALL os_pci_remove_supported(void) { return NV_FALSE; }
void NV_API_CALL os_pci_remove(void *handle) { (void)handle; }

static bool nvrmTriggerFlr(NVRMOpenAdapter *adapter) {
    using namespace NVRMOpenRegistry;
    auto *pci = adapter->pciDevice;
    const uint32_t expected = (static_cast<uint32_t>(adapter->info.pciDeviceId) << 16) | adapter->info.pciVendorId;
    if (!waitPciIdentity(pci, expected) || !pciInD0(pci)) {
        NVRM_LOG("FLR refused, PCI identity or D0 unconfirmed");
        return false;
    }
    // Leave DMA off even when the function cannot be reset.
    pci->setBusMasterEnable(false);

    constexpr UInt8 kDeviceCapabilities = 4, kDeviceControl = 8, kDeviceStatus = 10;
    constexpr UInt32 kFlrSupported = 1U << 28;
    constexpr UInt16 kTransactionsPending = 1U << 5, kInitiateFlr = 1U << 15;
    UInt8 pcieCap = 0;
    if (!pci->findPCICapability(kIOPCIPCIExpressCapability, &pcieCap) ||
        !pcieCap ||
        pcieCap > UINT8_MAX - kDeviceStatus) {
        NVRM_LOG("FLR unavailable, missing PCIe capability");
        return false;
    }
    const auto capabilities = pci->configRead32(pcieCap + kDeviceCapabilities);
    if (capabilities == UINT32_MAX || !(capabilities & kFlrSupported)) {
        NVRM_LOG("PCIe function does not advertise FLR");
        return false;
    }

    const auto saved = pci->saveDeviceState();
    if (!waitPciIdentity(pci, expected)) {
        NVRM_LOG("PCI identity mismatch or timeout after FLR save");
        return false;
    }
    bool triggered = false;
    if (saved != kIOReturnSuccess) {
        NVRM_LOG("PCI save before FLR failed (0x%x)", saved);
    } else if (!pciInD0(pci)) {
        NVRM_LOG("FLR skipped, PCI function left D0 during save");
    } else {
        constexpr unsigned kDrainTimeoutMs = 100, kResetDelayMs = 100;
        unsigned ms = 0;
        while (ms < kDrainTimeoutMs && (pci->configRead16(pcieCap + kDeviceStatus) & kTransactionsPending)) {
            IOSleep(1);
            ++ms;
        }
        if (!waitPciIdentity(pci, expected)) {
            NVRM_LOG("PCI identity mismatch or timeout before FLR");
            return false;
        }
        const auto control = pci->configRead16(pcieCap + kDeviceControl);
        if (ms == kDrainTimeoutMs || control == UINT16_MAX) {
            NVRM_LOG("FLR skipped, outstanding transactions or inaccessible device control");
        } else {
            pci->configWrite16(pcieCap + kDeviceControl, control | kInitiateFlr);
            triggered = true;
            IOSleep(kResetDelayMs);
        }
    }

    // Pair even a failed Doze request, but never replay config on a different function.
    if (!waitPciIdentity(pci, expected)) {
        NVRM_LOG("PCI identity mismatch or timeout before FLR restore");
        return false;
    }
    const auto result = pci->restoreDeviceState();
    if (result != kIOReturnSuccess || !waitPciIdentity(pci, expected) || !pciInD0(pci)) {
        NVRM_LOG("FLR restore failed or PCI identity/D0 unconfirmed (0x%x)", result);
        return false;
    }
    return triggered;
}

void NV_API_CALL os_pci_trigger_flr(void *handle) {
    auto *pci = static_cast<IOPCIDevice *>(handle);
    if (!pci)
        return;
    auto *adapter =
        NVRMOpenRegistry::findByBDF(0, pci->getBusNumber(), pci->getDeviceNumber(), pci->getFunctionNumber());
    if (!adapter || adapter->pciDevice != pci) {
        NVRM_LOG("FLR refused for unregistered PCI function");
        return;
    }
    if (!adapter->flrFailed && !nvrmTriggerFlr(adapter))
        adapter->flrFailed = true;
}

NV_STATUS NV_API_CALL os_enable_pci_req_atomics(void *handle, enum os_pci_req_atomics_type type) {
    (void)handle;
    (void)type;
    return NV_ERR_NOT_SUPPORTED;
}

// Darwin has no TDISP RUN state or protected BAR mapping.
NvBool NV_API_CALL os_is_tdisp_tdi_run_state(void *) { return NV_FALSE; }
void *NV_API_CALL os_map_device_paddr_range_protected(NvU64, NvU64) { return nullptr; }

void *NV_API_CALL os_map_kernel_space(NvU64 start, NvU64 size_bytes, NvU32 mode) {
    if (size_bytes == 0 || !nvrmCanSleep()) {
        return nullptr;
    }
    if (start == 0 && mode != NV_MEMORY_CACHED) {
        return nullptr;
    }
    IOLock *mapLock = NVRMOpenRegistry::getKernelMapLock();
    if (mapLock == nullptr) {
        return nullptr;
    }

    // kIOMapAnywhere is required when passing atAddress=0 to createMappingInTask().
    IOOptionBits mapOpts = kIOMapAnywhere | kIOMapInhibitCache;
    switch (mode) {
    case NV_MEMORY_WRITECOMBINED:
        mapOpts = kIOMapAnywhere | (rm_disable_iomap_wc() ? kIOMapInhibitCache : kIOMapWriteCombineCache);
        break;
    case NV_MEMORY_CACHED:
        mapOpts = kIOMapAnywhere | kIOMapCopybackCache;
        break;
    case NV_MEMORY_UNCACHED:
    default:
        mapOpts = kIOMapAnywhere | kIOMapInhibitCache;
        break;
    }

    IOMemoryDescriptor *desc = IOMemoryDescriptor::withAddressRange(static_cast<mach_vm_address_t>(start),
                                                                    static_cast<mach_vm_size_t>(size_bytes),
                                                                    kIODirectionInOut | kIOMemoryMapperNone,
                                                                    TASK_NULL);
    if (desc == nullptr) {
        return nullptr;
    }

    IOMemoryMap *map = desc->createMappingInTask(kernel_task, 0, mapOpts);
    if (map == nullptr) {
        desc->release();
        return nullptr;
    }

    auto *rec = static_cast<NVRMKernelMapping *>(IOMalloc(sizeof(NVRMKernelMapping)));
    if (rec == nullptr) {
        map->release();
        desc->release();
        return nullptr;
    }

    rec->memDesc = desc;
    rec->memMap = map;
    rec->virtualAddr = reinterpret_cast<void *>(map->getVirtualAddress());
    rec->physAddr = start;
    rec->length = size_bytes;

    IOLockLock(mapLock);
    rec->next = gKernelMapHead;
    gKernelMapHead = rec;
    IOLockUnlock(mapLock);

    return rec->virtualAddr;
}

void NV_API_CALL os_unmap_kernel_space(void *addr, NvU64 size_bytes) {
    (void)size_bytes;
    IOLock *mapLock = NVRMOpenRegistry::getKernelMapLock();
    if (addr == nullptr || mapLock == nullptr) {
        return;
    }

    NVRMKernelMapping *found = nullptr;
    IOLockLock(mapLock);
    NVRMKernelMapping **pp = &gKernelMapHead;
    while (*pp != nullptr) {
        if ((*pp)->virtualAddr == addr) {
            found = *pp;
            *pp = found->next;
            break;
        }
        pp = &(*pp)->next;
    }
    IOLockUnlock(mapLock);

    if (found != nullptr) {
        if (found->memMap != nullptr) {
            found->memMap->release();
        }
        if (found->memDesc != nullptr) {
            found->memDesc->release();
        }
        IOFree(found, sizeof(NVRMKernelMapping));
    }
}

NV_STATUS NV_API_CALL os_flush_cpu_cache_all(void) {
    __asm__ __volatile__("wbinvd" ::: "memory");
    return NV_OK;
}

NV_STATUS NV_API_CALL os_flush_user_cache(void) {
    __asm__ __volatile__("mfence" ::: "memory");
    return NV_OK;
}

void NV_API_CALL os_flush_cpu_write_combine_buffer(void) { __asm__ __volatile__("sfence" ::: "memory"); }

NvU8 NV_API_CALL os_io_read_byte(NvU32 address) {
    (void)address;
    return 0xFF;
}
NvU16 NV_API_CALL os_io_read_word(NvU32 address) {
    (void)address;
    return 0xFFFF;
}
NvU32 NV_API_CALL os_io_read_dword(NvU32 address) {
    (void)address;
    return 0xFFFFFFFFU;
}
void NV_API_CALL os_io_write_byte(NvU32 address, NvU8 value) {
    (void)address;
    (void)value;
}
void NV_API_CALL os_io_write_word(NvU32 address, NvU16 value) {
    (void)address;
    (void)value;
}
void NV_API_CALL os_io_write_dword(NvU32 address, NvU32 value) {
    (void)address;
    (void)value;
}

static char gOsBuildVersion[64] {};

NV_STATUS NV_API_CALL os_get_version_info(os_version_info *pOsVersionInfo) {
    if (pOsVersionInfo == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if (gOsBuildVersion[0] == '\0') {
        size_t sz = sizeof(gOsBuildVersion);
        if (sysctlbyname("kern.osversion", gOsBuildVersion, &sz, nullptr, 0) != 0) {
            strlcpy(gOsBuildVersion, "Darwin", sizeof(gOsBuildVersion));
        }
    }
    pOsVersionInfo->os_major_version = static_cast<NvU32>(version_major);
    pOsVersionInfo->os_minor_version = static_cast<NvU32>(version_minor);
    pOsVersionInfo->os_build_number = 0;
    pOsVersionInfo->os_build_version_str = gOsBuildVersion;
    pOsVersionInfo->os_build_date_plus_str = "macOS";
    return NV_OK;
}

NV_STATUS NV_API_CALL os_get_is_openrm(NvBool *bIsOpenRm) {
    if (bIsOpenRm == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    *bIsOpenRm = NV_TRUE;
    return NV_OK;
}

NvU64 NV_API_CALL os_get_max_user_va(void) { return 0x00007FFFFFFFFFFFULL; }
static NvU32 gNvRegEnableGpuFirmware = 1;
static NvU32 gNvRegEnableMsi = 1;
static NvU32 gNvRegLogOnRc = NV_TRUE;
static NvU32 gPreserveVideoMemory = NV_REG_PRESERVE_VIDEO_MEMORY_ALLOCATIONS_ENABLED;

nv_parm_t nv_parms[] {
    {const_cast<char *>("EnableGpuFirmware"), &gNvRegEnableGpuFirmware},
    {const_cast<char *>("EnableMSI"), &gNvRegEnableMsi},
    {const_cast<char *>(NV_REG_PRESERVE_VIDEO_MEMORY_ALLOCATIONS), &gPreserveVideoMemory},
    {const_cast<char *>(NV_REG_RM_LOGON_RC), &gNvRegLogOnRc},
    {nullptr, nullptr},
};

NV_STATUS NV_API_CALL os_registry_init(void) {
    int disabled = 0;
    if (PE_parse_boot_argn("-nvrmnopreserve", &disabled, sizeof(disabled))) {
        gPreserveVideoMemory = NV_REG_PRESERVE_VIDEO_MEMORY_ALLOCATIONS_DISABLED;
    }
    for (uint32_t i = 0; nv_parms[i].name != nullptr; ++i) {
        if (nv_parms[i].data != nullptr) {
            (void)rm_write_registry_dword(nullptr, nullptr, nv_parms[i].name, *nv_parms[i].data);
        }
    }
    using namespace NVRMOpenRegistry;
    const auto policy = runtimePowerPolicy();
    const NvU32 mode = policy == NVRMRuntimePowerPolicy::Disabled ? NV_REG_DYNAMIC_POWER_MANAGEMENT_NEVER
                       : policy == NVRMRuntimePowerPolicy::Fine   ? NV_REG_DYNAMIC_POWER_MANAGEMENT_FINE
                                                                  : NV_REG_DYNAMIC_POWER_MANAGEMENT_DEFAULT;
    const auto status = rm_write_registry_dword(nullptr, nullptr, NV_REG_DYNAMIC_POWER_MANAGEMENT, mode);
    if (status != NV_OK)
        return status;
    constexpr NvU32 kThresholdMiB = 200;
    return rm_write_registry_dword(
        nullptr, nullptr, NV_REG_DYNAMIC_POWER_MANAGEMENT_VIDEO_MEMORY_THRESHOLD, kThresholdMiB);
}
void NV_API_CALL os_disable_console_access(void) {
    if (NVRMOpenRegistry::disableBootConsoleForRm()) {
        os_flush_cpu_write_combine_buffer();
        IODelay(100);
    }
}

void NV_API_CALL os_enable_console_access(void) { NVRMOpenRegistry::enableBootConsoleForRm(); }
NvBool NV_API_CALL os_is_bif_reset_supported(void *handle) {
    (void)handle;
    return NV_FALSE;
}
NvBool NV_API_CALL os_is_efi_enabled(void) { return NV_TRUE; }
NvBool NV_API_CALL os_is_vgx_hyper(void) { return NV_FALSE; }
NV_STATUS NV_API_CALL os_inject_vgx_msi(NvU16 domain, NvU64 addr, NvU32 data) {
    (void)domain;
    (void)addr;
    (void)data;
    return NV_ERR_NOT_SUPPORTED;
}
NvBool NV_API_CALL os_is_grid_supported(void) { return NV_FALSE; }
NvU32 NV_API_CALL os_get_grid_csp_support(void) { return 0; }
NvBool NV_API_CALL os_is_nvswitch_present(void) { return NV_FALSE; }
NvBool NV_API_CALL os_supports_kernel_suspend_notifiers(void) { return NV_FALSE; }
NvBool NV_API_CALL os_is_init_ns(void) { return NV_TRUE; }

NV_STATUS NV_API_CALL os_lock_user_pages(void *addr, NvU64 pageCount, void **pPrivate, NvU32 flags) {
    (void)addr;
    (void)pageCount;
    (void)pPrivate;
    (void)flags;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_lookup_user_io_memory(void *addr, NvU64 pageCount, NvU64 **physAddrs) {
    (void)addr;
    (void)pageCount;
    (void)physAddrs;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_unlock_user_pages(NvU64 pageCount, void *pPrivate, NvU32 flags) {
    (void)pageCount;
    (void)pPrivate;
    (void)flags;
    return NV_ERR_NOT_SUPPORTED;
}

NV_STATUS NV_API_CALL os_get_smbios_header(NvU64 *pSmbsAddr) {
    (void)pSmbsAddr;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_get_acpi_rsdp_from_uefi(NvU32 *pRsdpAddr) {
    (void)pRsdpAddr;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL os_add_record_for_crashLog(void *pbuffer, NvU32 size) {
    (void)pbuffer;
    (void)size;
}
void NV_API_CALL os_delete_record_for_crashLog(void *pbuffer) { (void)pbuffer; }
NV_STATUS NV_API_CALL os_call_vgpu_vfio(void *pvgpu_vfio_info, NvU32 cmd_type) {
    (void)pvgpu_vfio_info;
    (void)cmd_type;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_device_vm_present(void) { return NV_ERR_NOT_SUPPORTED; }
NV_STATUS NV_API_CALL os_numa_memblock_size(NvU64 *memblock_size) {
    (void)memblock_size;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_alloc_pages_node(NvS32 nid, NvU32 size, NvU32 flag, NvU64 *pAddress) {
    (void)nid;
    (void)size;
    (void)flag;
    (void)pAddress;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_get_page(NvU64 address) {
    (void)address;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_put_page(NvU64 address) {
    (void)address;
    return NV_ERR_NOT_SUPPORTED;
}
NvU32 NV_API_CALL os_get_page_refcount(NvU64 address) {
    (void)address;
    return 0;
}
NvU32 NV_API_CALL os_count_tail_pages(NvU64 address) {
    (void)address;
    return 0;
}

struct NVFbsrFile {
    struct Extent {
        NvU64 base;
        IOBufferMemoryDescriptor *memory;
        Extent *next;
    };
    Extent *head;
    NvU64 length;
    NvU64 restored;
    bool failed;

    NV_STATUS transfer(NvU8 *buffer, NvU64 size, NvU64 offset, bool write) {
        constexpr NvU64 window = 64ULL << 10;
        static_assert(ANON_CHUNK_SIZE % window == 0);
        if ((!buffer && size) || offset > INT64_MAX || size > INT64_MAX - offset || (!write && offset + size > length))
            return NV_ERR_INVALID_ARGUMENT;
        while (size) {
            const NvU64 base = offset - offset % ANON_CHUNK_SIZE;
            auto **slot = &head;
            while (*slot && (*slot)->base < base)
                slot = &(*slot)->next;
            const auto within = offset % window;
            const auto bytes = size < window - within ? size : window - within;
            if ((!*slot || (*slot)->base != base) && write) {
                auto *extent = static_cast<Extent *>(IOMalloc(sizeof(Extent)));
                if (!extent)
                    return NV_ERR_NO_MEMORY;
                // A null task leaves the pageable memory entry unmapped between transfers.
                extent->memory = IOBufferMemoryDescriptor::inTaskWithOptions(
                    nullptr, kIOMemoryPageable | kIODirectionInOut, ANON_CHUNK_SIZE, PAGE_SIZE);
                if (!extent->memory) {
                    IOFree(extent, sizeof(Extent));
                    return NV_ERR_NO_MEMORY;
                }
                extent->base = base;
                extent->next = *slot;
                *slot = extent;
            }
            if (!*slot || (*slot)->base != base) {
                memset(buffer, 0, bytes);
            } else {
                auto *map = (*slot)->memory->createMappingInTask(
                    kernel_task, 0, kIOMapAnywhere, offset - base - within, window);
                if (!map || !map->getVirtualAddress()) {
                    OSSafeReleaseNULL(map);
                    return NV_ERR_NO_MEMORY;
                }
                auto *ptr = reinterpret_cast<NvU8 *>(map->getVirtualAddress()) + within;
                if (write)
                    memcpy(ptr, buffer, bytes);
                else
                    memcpy(buffer, ptr, bytes);
                map->release();
            }
            offset += bytes;
            buffer += bytes;
            size -= bytes;
        }
        if (write && offset > length)
            length = offset;
        return NV_OK;
    }
};

NV_STATUS NV_API_CALL os_allocate_temporary_file(void **ppFile, NvU64 size) {
    if (!ppFile)
        return NV_ERR_INVALID_ARGUMENT;
    *ppFile = nullptr;
    if (size > INT64_MAX)
        return NV_ERR_INVALID_ARGUMENT;
    // RM's reservation is an estimate. The unreserved save path starts at zero.
    *ppFile = IOMallocZero(sizeof(NVFbsrFile));
    return *ppFile ? NV_OK : NV_ERR_NO_MEMORY;
}

void NV_API_CALL os_close_file(void *pFile) {
    auto *file = static_cast<NVFbsrFile *>(pFile);
    if (!file)
        return;
    gFbsrReadbackComplete = !file->failed && file->length && file->restored == file->length;
    while (file->head) {
        auto *extent = file->head;
        file->head = extent->next;
        extent->memory->release();
        IOFree(extent, sizeof(*extent));
    }
    IOFree(file, sizeof(*file));
}

NV_STATUS NV_API_CALL os_write_file(void *pFile, NvU8 *pBuffer, NvU64 size, NvU64 offset) {
    auto *file = static_cast<NVFbsrFile *>(pFile);
    if (!file)
        return NV_ERR_INVALID_ARGUMENT;
    // FBSR saves and restores the same contiguous stream, even across partial windows.
    file->failed |= offset != file->length || file->restored;
    const auto status = file->transfer(pBuffer, size, offset, true);
    file->failed |= status != NV_OK;
    return status;
}

NV_STATUS NV_API_CALL os_read_file(void *pFile, NvU8 *pBuffer, NvU64 size, NvU64 offset) {
    auto *file = static_cast<NVFbsrFile *>(pFile);
    if (!file)
        return NV_ERR_INVALID_ARGUMENT;
    const auto status = file->transfer(pBuffer, size, offset, false);
    file->failed |= status != NV_OK || offset != file->restored;
    if (!file->failed)
        file->restored += size;
    return status;
}

nv_cap_t *NV_API_CALL os_nv_cap_create_dir_entry(nv_cap_t *parent, const char *name, int mode) {
    (void)parent;
    (void)name;
    (void)mode;
    return nullptr;
}
nv_cap_t *NV_API_CALL os_nv_cap_create_file_entry(nv_cap_t *parent, const char *name, int mode) {
    (void)parent;
    (void)name;
    (void)mode;
    return nullptr;
}
void NV_API_CALL os_nv_cap_destroy_entry(nv_cap_t *cap) { (void)cap; }
int NV_API_CALL os_nv_cap_validate_and_dup_fd(const nv_cap_t *cap, int fd) {
    (void)cap;
    (void)fd;
    return -1;
}
void NV_API_CALL os_nv_cap_close_fd(int fd) { (void)fd; }
NvS32 NV_API_CALL os_imex_channel_get(NvU64 id) {
    (void)id;
    return -1;
}
NvS32 NV_API_CALL os_imex_channel_count(void) { return 0; }
NV_STATUS NV_API_CALL os_tegra_igpu_perf_boost(void *nv, NvBool enable, NvU32 duration, int boost) {
    (void)nv;
    (void)enable;
    (void)duration;
    (void)boost;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_get_tegra_platform(NvU32 *mode) {
    (void)mode;
    return NV_ERR_NOT_SUPPORTED;
}
NvU64 NV_API_CALL os_get_reclaimable_memory_usage(void) { return 0; }
NV_STATUS NV_API_CALL os_get_numa_node_memory_usage(NvS32 nodeId, NvU64 *freeMem, NvU64 *totalMem) {
    (void)nodeId;
    (void)freeMem;
    (void)totalMem;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_numa_add_gpu_memory(void *handle, NvU64 offset, NvU64 size, NvU32 *nodeId) {
    (void)handle;
    (void)offset;
    (void)size;
    (void)nodeId;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_numa_remove_gpu_memory(void *handle, NvU64 offset, NvU64 size, NvU32 nodeId) {
    (void)handle;
    (void)offset;
    (void)size;
    (void)nodeId;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_offline_page_at_address(NvU64 address) {
    (void)address;
    return NV_ERR_NOT_SUPPORTED;
}
void *NV_API_CALL os_get_pid_info(void) { return nullptr; }
void NV_API_CALL os_put_pid_info(void *pid_info) { (void)pid_info; }
NV_STATUS NV_API_CALL os_find_ns_pid(void *pid_info, NvU32 *ns_pid) {
    (void)pid_info;
    if (ns_pid != nullptr) {
        *ns_pid = os_get_current_process();
    }
    return NV_OK;
}
NV_STATUS NV_API_CALL os_iommu_sva_bind(void *arg, void **handle, NvU32 *pasid) {
    (void)arg;
    (void)handle;
    (void)pasid;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL os_iommu_sva_unbind(void *handle) { (void)handle; }
NV_STATUS NV_API_CALL os_read_device_certificate(void *nv_state, NvU8 *pBuffer, NvU32 *pBufferSize) {
    (void)nv_state;
    (void)pBuffer;
    (void)pBufferSize;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_read_device_cert_digests(void *nv_state,
                                                  const NvU8 *pCertChain,
                                                  NvU32 certChainSize,
                                                  NvU8 *pTsmDigest,
                                                  NvU8 *pLocalDigest,
                                                  NvU32 *pDigestSize) {
    (void)nv_state;
    (void)pCertChain;
    (void)certChainSize;
    (void)pTsmDigest;
    (void)pLocalDigest;
    (void)pDigestSize;
    return NV_ERR_NOT_SUPPORTED;
}
void *NV_API_CALL os_cgroup_for_pid(int pid, void *pidInfo, int impl) {
    (void)pid;
    (void)pidInfo;
    (void)impl;
    return nullptr;
}

int NV_API_CALL nv_dev_vprintf(struct nv_state_t *nv, NV_LOG_LEVEL level, const char *fmt, va_list ap) {
    if (fmt == nullptr) {
        return 0;
    }
    if (level < NV_LOG_LEVEL_WARNING && !NVRMOpenRegistry::gDebugLogging) {
        return 0;
    }
    char msg[512];
    int written = vsnprintf(msg, sizeof(msg), fmt, ap);
    if (nv != nullptr) {
        IOLog("NVRMOpen[%04x:%02x:%02x.%u] (lvl=%u): %s",
              nv->pci_info.domain,
              nv->pci_info.bus,
              nv->pci_info.slot,
              nv->pci_info.function,
              static_cast<unsigned>(level),
              msg);
    } else {
        IOLog("NVRMOpen (lvl=%u): %s", static_cast<unsigned>(level), msg);
    }
    return written;
}
}

bool NVRMOpenRegistry::displayWriteCombineAllowed() { return !rm_disable_iomap_wc(); }

bool NVRMOpenRegistry::lookupKernelMappingPhys(const void *virtualAddr, uint64_t &outPhysAddr, uint64_t &outLength) {
    IOLock *mapLock = getKernelMapLock();
    if (!virtualAddr || !mapLock)
        return false;
    NVScopedLock guard(mapLock);
    for (NVRMKernelMapping *cur = gKernelMapHead; cur != nullptr; cur = cur->next) {
        if (cur->virtualAddr != virtualAddr)
            continue;
        if ((cur->memMap->getMapOptions() & kIOMapCacheMask) != kIOMapWriteCombineCache)
            return false;
        outPhysAddr = cur->physAddr;
        outLength = cur->length;
        return true;
    }
    return false;
}
