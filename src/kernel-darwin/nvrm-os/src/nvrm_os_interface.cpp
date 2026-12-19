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
#include <libkern/c++/OSBoolean.h>
#include <libkern/copyio.h>
#include <libkern/version.h>
#include <libkern/locks.h>
#include <libkern/sysctl.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <kern/clock.h>
#include <kern/locks.h>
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

const NvBool nv_is_rm_firmware_supported_os = NV_TRUE;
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

static constexpr uint32_t kWorkQueueCapacity = 256U;

struct os_work_queue {
    IOSimpleLock *lock;
    thread_call_t drainCall;
    void *ring[kWorkQueueCapacity];
    uint32_t head;
    uint32_t tail;
    uint32_t count;
    bool draining;
    volatile SInt32 flushing;
};

static inline bool nvrmCanSleep() { return (!ml_at_interrupt_context() && ml_get_interrupts_enabled()); }

static constexpr size_t kNiceOverrideSlots = 8U;
static thread_t sNiceOverrideThreads[kNiceOverrideSlots] {};

namespace NVRMOpenRegistry {

bool nvrmTaskHasHighInterleaveEntitlement() {
    if (!nvrmCanSleep()) {
        return false;
    }
    task_t task = current_task();
    if (task == TASK_NULL) {
        return false;
    }
    static constexpr const char *kKeys[] = {
        "com.apple.private.allow-explicit-graphics-priority",
        "com.apple.private.windowmanager",
    };
    for (const char *key : kKeys) {
        OSObject *obj = IOUserClient::copyClientEntitlement(task, key);
        const bool granted = (obj == kOSBooleanTrue);
        OSSafeReleaseNULL(obj);
        if (granted) {
            return true;
        }
    }
    return false;
}

int nvrmPushNiceAccessOverride() {
    thread_t self = current_thread();
    for (size_t i = 0; i < kNiceOverrideSlots; ++i) {
        thread_t expected = nullptr;
        if (__atomic_compare_exchange_n(
                &sNiceOverrideThreads[i], &expected, self, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

void nvrmPopNiceAccessOverride(int slot) {
    if (slot >= 0 && static_cast<size_t>(slot) < kNiceOverrideSlots) {
        __atomic_store_n(&sNiceOverrideThreads[slot], nullptr, __ATOMIC_RELEASE);
    }
}

} // namespace NVRMOpenRegistry

static void nvrmWorkQueueDrain(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p1;
    auto *queue = static_cast<os_work_queue *>(p0);
    if (queue == nullptr || queue->lock == nullptr) {
        return;
    }

    for (;;) {
        void *rmData = nullptr;
        const IOInterruptState state = IOSimpleLockLockDisableInterrupt(queue->lock);
        if (queue->count > 0) {
            rmData = queue->ring[queue->head];
            queue->ring[queue->head] = nullptr;
            queue->head = (queue->head + 1U) % kWorkQueueCapacity;
            queue->count--;
        } else {
            queue->draining = false;
            IOSimpleLockUnlockEnableInterrupt(queue->lock, state);
            return;
        }
        IOSimpleLockUnlockEnableInterrupt(queue->lock, state);

        if (rmData != nullptr) {
            rm_execute_work_item(nullptr, rmData);
        }
    }
}

namespace NVRMOpenRegistry {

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

void freeWorkQueue(os_work_queue *queue) {
    if (queue == nullptr) {
        return;
    }
    os_flush_work_queue(queue, NV_TRUE);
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
#ifdef DEBUG
        NVRM_LOG("os_free_mem: corrupted magic at %p", address);
#else
        NVRM_LOG("os_free_mem: corrupted magic");
#endif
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
    const uid_t uid = kauth_cred_getuid(kauth_cred_get());
    if (uid == 0) {
        return NV_TRUE;
    }
    // macOS WindowServer runs as uid 88 (_windowserver) with IOAccelerator high-priority entitlement;
    // permit RS_ACCESS_NICE so NVA06C_CTRL_INTERLEAVE_LEVEL_HIGH succeeds for compositor channels.
    if (accessRight == RS_ACCESS_NICE) {
        if (uid == 88) {
            return NV_TRUE;
        }
        thread_t self = current_thread();
        for (size_t i = 0; i < kNiceOverrideSlots; ++i) {
            if (__atomic_load_n(&sNiceOverrideThreads[i], __ATOMIC_ACQUIRE) == self) {
                return NV_TRUE;
            }
        }
    }
    return NV_FALSE;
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

NvS32 NV_API_CALL os_vsnprintf(char *buf, NvU32 size, const char *fmt, va_list arglist) {
    return static_cast<NvS32>(vsnprintf(buf, static_cast<size_t>(size), fmt, arglist));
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
    // Called from primary hard ISR (GPU lock trylock); must not take a sleeping mutex.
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

NV_STATUS NV_API_CALL os_queue_work_item(struct os_work_queue *queue, void *pData) {
    if (queue == nullptr || queue->lock == nullptr || queue->drainCall == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    bool needKick = false;
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(queue->lock);
    if (queue->count >= kWorkQueueCapacity) {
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
    if (queue == nullptr || queue->lock == nullptr) {
        return NV_OK;
    }
    if (is_unload != NV_FALSE) {
        OSIncrementAtomic(&queue->flushing);
    }
    uint32_t waitedMs = 0;
    uint32_t remCount = 0;
    bool stillDraining = false;
    while (waitedMs < 5000U) {
        const IOInterruptState state = IOSimpleLockLockDisableInterrupt(queue->lock);
        remCount = queue->count;
        stillDraining = queue->draining;
        IOSimpleLockUnlockEnableInterrupt(queue->lock, state);
        if (remCount == 0 && !stillDraining) {
            break;
        }
        if (!nvrmCanSleep()) {
            IODelay(1000);
        } else {
            IOSleep(1);
        }
        waitedMs++;
    }
    if (remCount > 0 || stillDraining) {
        NVRM_LOG("os_flush_work_queue: timed out after %u iters (count=%u draining=%u unload=%u)",
                 waitedMs,
                 remCount,
                 stillDraining ? 1U : 0U,
                 is_unload != NV_FALSE ? 1U : 0U);
    }
    if (is_unload != NV_FALSE) {
        OSDecrementAtomic(&queue->flushing);
    }
    return NV_OK;
}

NvBool NV_API_CALL os_is_queue_flush_ongoing(struct os_work_queue *queue) {
    if (queue == nullptr) {
        return NV_FALSE;
    }
    return (queue->flushing != 0) ? NV_TRUE : NV_FALSE;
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

void NV_API_CALL os_pci_trigger_flr(void *handle) {
    auto *pci = static_cast<IOPCIDevice *>(handle);
    if (pci == nullptr) {
        return;
    }

    UInt8 pcieCap = 0;
    if (pci->findPCICapability(kIOPCIPCIExpressCapability, &pcieCap) == 0 || pcieCap == 0) {
        return;
    }

    // PCIe Device Capabilities (cap + 0x04) bit 28 advertises Function Level Reset support.
    const UInt32 devCap = pci->configRead32(static_cast<UInt8>(pcieCap + 0x04U));
    if ((devCap & (1U << 28)) == 0U) {
        return;
    }

    if (pci->saveDeviceState() != kIOReturnSuccess) {
        NVRM_LOG("os_pci_trigger_flr: saveDeviceState failed, skipping FLR");
        return;
    }

    const bool canSleep = nvrmCanSleep();
    pci->setBusMasterEnable(false);

    // Wait up to 100 ms for PCIe Device Status (cap + 0x0A) Transactions Pending (bit 5) to clear.
    for (uint32_t ms = 0; ms < 100U; ++ms) {
        const UInt16 devSts = pci->configRead16(static_cast<UInt8>(pcieCap + 0x0AU));
        if ((devSts & 0x0020U) == 0U) {
            break;
        }
        if (canSleep) {
            IOSleep(1);
        } else {
            IODelay(1000);
        }
    }

    // Assert Initiate Function Level Reset (PCIe Device Control cap + 0x08 bit 15).
    const UInt16 devCtl = pci->configRead16(static_cast<UInt8>(pcieCap + 0x08U));
    pci->configWrite16(static_cast<UInt8>(pcieCap + 0x08U), static_cast<UInt16>(devCtl | 0x8000U));

    if (canSleep) {
        IOSleep(100);
    } else {
        IODelay(100000);
    }

    // Poll Vendor ID until Configuration Request Retry Status clears (up to 1000 ms).
    for (uint32_t ms = 0; ms < 1000U; ++ms) {
        const UInt16 vid = pci->configRead16(kIOPCIConfigVendorID);
        if (vid != 0xFFFFU && vid != 0x0000U) {
            break;
        }
        if (canSleep) {
            IOSleep(1);
        } else {
            IODelay(1000);
        }
    }

    (void)pci->restoreDeviceState();
    NVRM_DBG("os_pci_trigger_flr: PCIe FLR completed");
}

NV_STATUS NV_API_CALL os_enable_pci_req_atomics(void *handle, enum os_pci_req_atomics_type type) {
    (void)handle;
    (void)type;
    return NV_ERR_NOT_SUPPORTED;
}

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

    IOMemoryDescriptor *desc = IOMemoryDescriptor::withPhysicalAddress(
        static_cast<IOPhysicalAddress>(start), static_cast<IOByteCount>(size_bytes), kIODirectionInOut);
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
NV_STATUS NV_API_CALL os_registry_init(void) {
    int noPreserveVram = 0;
    const bool disablePreserveVram =
        PE_parse_boot_argn("-nvnopreservevram", &noPreserveVram, sizeof(noPreserveVram)) != 0;
    for (uint32_t i = 0; nv_parms[i].name != nullptr; ++i) {
        if (nv_parms[i].data != nullptr) {
            NvU32 value = *nv_parms[i].data;
            if (disablePreserveVram && strcmp(nv_parms[i].name, "PreserveVideoMemoryAllocations") == 0) {
                value = 0;
            }
            (void)rm_write_registry_dword(nullptr, nullptr, nv_parms[i].name, value);
        }
    }
    return NV_OK;
}
static volatile SInt32 gConsoleDisableDepth = 0;

void NV_API_CALL os_disable_console_access(void) {
    if (OSIncrementAtomic(&gConsoleDisableDepth) == 0) {
        if (IOPlatformExpert *platform = IOService::getPlatform()) {
            (void)platform->setConsoleInfo(nullptr, kPEDisableScreen);
        }
        os_flush_cpu_write_combine_buffer();
        IODelay(100);
    }
}

void NV_API_CALL os_enable_console_access(void) {
    if (OSDecrementAtomic(&gConsoleDisableDepth) == 1) {
        if (!NVRMOpenRegistry::isBootConsoleHandedOff()) {
            if (IOPlatformExpert *platform = IOService::getPlatform()) {
                (void)platform->setConsoleInfo(nullptr, kPEEnableScreen);
            }
        }
    }
}
NvBool NV_API_CALL os_is_bif_reset_supported(void *handle) {
    (void)handle;
    return NV_FALSE;
}
NvBool NV_API_CALL os_is_efi_enabled(void) { return NV_TRUE; }
NvBool NV_API_CALL os_is_xen_dom0(void) { return NV_FALSE; }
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
NV_STATUS NV_API_CALL os_match_mmap_offset(void *pAllocPrivate, NvU64 offset, NvU64 *pPageIndex) {
    (void)pAllocPrivate;
    (void)offset;
    (void)pPageIndex;
    return NV_ERR_OBJECT_NOT_FOUND;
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
void NV_API_CALL os_free_pages_phys(NvU64 address, NvU32 size) {
    (void)address;
    (void)size;
}
} // extern "C"

namespace {

static constexpr uint64_t kTempFileChunkShift = 16ULL;
static constexpr uint64_t kTempFileChunkSize = 1ULL << kTempFileChunkShift; // 64 KiB (matches FBSR_TYPE_FILE scratch)
static constexpr uint64_t kTempFileChunkMask = kTempFileChunkSize - 1ULL;
static constexpr uint32_t kTempFileInitSlots = 1024U;    // 64 MiB initial slot table (8 KiB)
static constexpr uint32_t kTempFileMaxChunks = 524288U;  // 32 GiB ceiling
static constexpr uint64_t kTempFileMaxBytes = static_cast<uint64_t>(kTempFileMaxChunks) << kTempFileChunkShift;

struct NVRMTempFile {
    uint8_t **chunks;
    uint32_t chunkCapacity;
    uint32_t residentChunks;
    uint64_t reservedSize;
    uint64_t logicalSize;
    uint64_t writeBytes;
    uint64_t readBytes;
    uint64_t zeroSkippedBytes;
};

static bool tempFileRangeIsZero(const uint8_t *buf, uint64_t len) {
    uint64_t i = 0;
    while (i + sizeof(uint64_t) <= len) {
        uint64_t word = 0;
        memcpy(&word, buf + i, sizeof(word));
        if (word != 0ULL) {
            return false;
        }
        i += sizeof(uint64_t);
    }
    while (i < len) {
        if (buf[i] != 0U) {
            return false;
        }
        ++i;
    }
    return true;
}

static bool tempFileEnsureCapacity(NVRMTempFile *file, uint64_t neededChunks) {
    if (neededChunks <= file->chunkCapacity) {
        return true;
    }
    if (neededChunks > kTempFileMaxChunks) {
        return false;
    }
    uint64_t newCap = file->chunkCapacity ? static_cast<uint64_t>(file->chunkCapacity) : kTempFileInitSlots;
    while (newCap < neededChunks) {
        newCap *= 2ULL;
    }
    if (newCap > kTempFileMaxChunks) {
        newCap = kTempFileMaxChunks;
    }
    const size_t newBytes = static_cast<size_t>(newCap) * sizeof(uint8_t *);
    auto **newTable = static_cast<uint8_t **>(IOMallocZero(newBytes));
    if (newTable == nullptr) {
        return false;
    }
    if (file->chunks != nullptr) {
        if (file->chunkCapacity > 0U) {
            memcpy(newTable, file->chunks, static_cast<size_t>(file->chunkCapacity) * sizeof(uint8_t *));
            IOFree(file->chunks, static_cast<size_t>(file->chunkCapacity) * sizeof(uint8_t *));
        }
    }
    file->chunks = newTable;
    file->chunkCapacity = static_cast<uint32_t>(newCap);
    return true;
}

} // namespace

extern "C" {

NV_STATUS NV_API_CALL os_allocate_temporary_file(void **ppFile, NvU64 size) {
    if (ppFile == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    *ppFile = nullptr;
    if (size > kTempFileMaxBytes) {
        return NV_ERR_NO_MEMORY;
    }

    uint64_t totalRam = 0;
    size_t ramSz = sizeof(totalRam);
    if (sysctlbyname("hw.memsize", &totalRam, &ramSz, nullptr, 0) == 0 && totalRam != 0ULL) {
        const uint64_t limit = (totalRam / 4ULL) * 3ULL;
        if (size > limit) {
            NVRM_LOG("FBSR store: requested %llu MiB exceeds 75%% of host RAM (%llu MiB)",
                     static_cast<unsigned long long>(size >> 20),
                     static_cast<unsigned long long>(totalRam >> 20));
            return NV_ERR_NO_MEMORY;
        }
    }

    const uint64_t neededChunks =
        (size == 0ULL) ? kTempFileInitSlots : ((size + kTempFileChunkMask) >> kTempFileChunkShift);
    if (neededChunks > kTempFileMaxChunks) {
        return NV_ERR_NO_MEMORY;
    }

    auto *file = static_cast<NVRMTempFile *>(IOMallocZero(sizeof(NVRMTempFile)));
    if (file == nullptr) {
        return NV_ERR_NO_MEMORY;
    }
    file->reservedSize = size;
    if (!tempFileEnsureCapacity(file, neededChunks)) {
        IOFree(file, sizeof(NVRMTempFile));
        return NV_ERR_NO_MEMORY;
    }
    *ppFile = file;
    return NV_OK;
}

void NV_API_CALL os_close_file(void *pFile) {
    if (pFile == nullptr) {
        return;
    }
    auto *file = static_cast<NVRMTempFile *>(pFile);
    if (file->reservedSize != 0ULL || file->writeBytes != 0ULL || file->readBytes != 0ULL) {
        const uint64_t residentBytes = static_cast<uint64_t>(file->residentChunks) << kTempFileChunkShift;
        NVRM_LOG("FBSR store: reserved=%llu MiB saved=%llu MiB restored=%llu MiB resident=%llu MiB zeroSkipped=%llu MiB",
                 static_cast<unsigned long long>(file->reservedSize >> 20),
                 static_cast<unsigned long long>(file->writeBytes >> 20),
                 static_cast<unsigned long long>(file->readBytes >> 20),
                 static_cast<unsigned long long>(residentBytes >> 20),
                 static_cast<unsigned long long>(file->zeroSkippedBytes >> 20));
    }
    if (file->chunks != nullptr) {
        for (uint32_t i = 0; i < file->chunkCapacity; ++i) {
            if (file->chunks[i] != nullptr) {
                IOFree(file->chunks[i], static_cast<vm_size_t>(kTempFileChunkSize));
                file->chunks[i] = nullptr;
            }
        }
        IOFree(file->chunks, static_cast<size_t>(file->chunkCapacity) * sizeof(uint8_t *));
        file->chunks = nullptr;
    }
    IOFree(file, sizeof(NVRMTempFile));
}

NV_STATUS NV_API_CALL os_write_file(void *pFile, NvU8 *pBuffer, NvU64 size, NvU64 offset) {
    if (pFile == nullptr || (size != 0ULL && pBuffer == nullptr)) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if (size == 0ULL) {
        return NV_OK;
    }
    if (size > UINT64_MAX - offset) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    auto *file = static_cast<NVRMTempFile *>(pFile);
    const uint64_t endOff = offset + size;
    if (endOff > (static_cast<uint64_t>(kTempFileMaxChunks) << kTempFileChunkShift)) {
        return NV_ERR_NO_MEMORY;
    }
    const uint64_t neededChunks = (endOff + kTempFileChunkMask) >> kTempFileChunkShift;
    if (!tempFileEnsureCapacity(file, neededChunks)) {
        return NV_ERR_NO_MEMORY;
    }

    uint64_t curOff = offset;
    uint64_t remaining = size;
    const uint8_t *src = pBuffer;
    while (remaining > 0ULL) {
        const uint32_t chunkIdx = static_cast<uint32_t>(curOff >> kTempFileChunkShift);
        const uint64_t inChunk = curOff & kTempFileChunkMask;
        const uint64_t avail = kTempFileChunkSize - inChunk;
        const uint64_t n = (remaining < avail) ? remaining : avail;
        const bool allZero = tempFileRangeIsZero(src, n);

        uint8_t *chunk = file->chunks[chunkIdx];
        if (chunk == nullptr) {
            if (allZero) {
                file->zeroSkippedBytes += n;
            } else {
                chunk = static_cast<uint8_t *>(
                    (n == kTempFileChunkSize) ? IOMalloc(static_cast<vm_size_t>(kTempFileChunkSize))
                                              : IOMallocZero(static_cast<vm_size_t>(kTempFileChunkSize)));
                if (chunk == nullptr) {
                    return NV_ERR_NO_MEMORY;
                }
                file->chunks[chunkIdx] = chunk;
                ++file->residentChunks;
                memcpy(chunk + inChunk, src, static_cast<size_t>(n));
            }
        } else if (allZero && inChunk == 0ULL && n == kTempFileChunkSize) {
            IOFree(chunk, static_cast<vm_size_t>(kTempFileChunkSize));
            file->chunks[chunkIdx] = nullptr;
            if (file->residentChunks > 0U) {
                --file->residentChunks;
            }
            file->zeroSkippedBytes += n;
        } else {
            memcpy(chunk + inChunk, src, static_cast<size_t>(n));
        }

        curOff += n;
        src += n;
        remaining -= n;
    }
    if (endOff > file->logicalSize) {
        file->logicalSize = endOff;
    }
    file->writeBytes += size;
    return NV_OK;
}

NV_STATUS NV_API_CALL os_read_file(void *pFile, NvU8 *pBuffer, NvU64 size, NvU64 offset) {
    if (pFile == nullptr || (size != 0ULL && pBuffer == nullptr)) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if (size == 0ULL) {
        return NV_OK;
    }
    if (size > UINT64_MAX - offset) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    auto *file = static_cast<NVRMTempFile *>(pFile);
    uint64_t curOff = offset;
    uint64_t remaining = size;
    uint8_t *dst = pBuffer;
    while (remaining > 0ULL) {
        const uint64_t chunkIdx64 = curOff >> kTempFileChunkShift;
        const uint64_t inChunk = curOff & kTempFileChunkMask;
        const uint64_t avail = kTempFileChunkSize - inChunk;
        const uint64_t n = (remaining < avail) ? remaining : avail;

        const uint8_t *chunk =
            (chunkIdx64 < file->chunkCapacity) ? file->chunks[static_cast<uint32_t>(chunkIdx64)] : nullptr;
        if (chunk == nullptr) {
            memset(dst, 0, static_cast<size_t>(n));
        } else {
            memcpy(dst, chunk + inChunk, static_cast<size_t>(n));
        }

        curOff += n;
        dst += n;
        remaining -= n;
    }
    file->readBytes += size;
    return NV_OK;
}
NV_STATUS NV_API_CALL os_open_readonly_file(const char *filename, void **ppFile) {
    (void)filename;
    (void)ppFile;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL os_open_and_read_file(const char *filename, NvU8 *buf, NvU64 count) {
    (void)filename;
    (void)buf;
    (void)count;
    return NV_ERR_NOT_SUPPORTED;
}

nv_cap_t *NV_API_CALL os_nv_cap_init(const char *path) {
    (void)path;
    return nullptr;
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

bool NVRMOpenRegistry::lookupKernelMappingPhys(const void *virtualAddr,
                                               uint64_t *outPhysAddr,
                                               uint64_t *outLength,
                                               bool requireWC) {
    if (virtualAddr == nullptr || outPhysAddr == nullptr) {
        return false;
    }
    IOLock *mapLock = NVRMOpenRegistry::getKernelMapLock();
    if (mapLock == nullptr) {
        return false;
    }
    bool found = false;
    IOLockLock(mapLock);
    for (NVRMKernelMapping *cur = gKernelMapHead; cur != nullptr; cur = cur->next) {
        if (cur->virtualAddr == virtualAddr) {
            if (requireWC && (cur->memMap->getMapOptions() & kIOMapCacheMask) != kIOMapWriteCombineCache) {
                break;
            }
            *outPhysAddr = cur->physAddr;
            if (outLength != nullptr) {
                *outLength = cur->length;
            }
            found = true;
            break;
        }
    }
    IOLockUnlock(mapLock);
    return found;
}
