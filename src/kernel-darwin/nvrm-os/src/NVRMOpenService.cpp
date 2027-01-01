//
// NVRMOpenService.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>

#include <libkern/libkern.h>
#include <libkern/OSAtomic.h>
#include <kern/clock.h>
#include <kern/thread.h>
#include <kern/clock.h>
#include <kern/sched_prim.h>
#include <i386/proc_reg.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMessage.h>
#include <IOKit/pwr_mgt/RootDomain.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/acpi/IOACPIPlatformDevice.h>
#include <pexpert/pexpert.h>

#include "../../../NVGpuCapabilities.h"
#include "NVRMOpen/NVRMOpenService.hpp"
#include "NVRMOpen/NVDisplayFramebuffer.hpp"
#include "NVRMOpen/NVAGDC.hpp"

extern "C" {
#include <os-interface.h>
#include <nvmisc.h>
#include <pfmReqHndlr.h>
#include <kernel/platform/nvpcf.h>
}

static constexpr uint32_t kBar1MiBShift = 20U;
static constexpr uint64_t kBar1MiB = 1ULL << kBar1MiBShift;
static constexpr uint64_t kBar1MiBMask = kBar1MiB - 1U;
static constexpr uint8_t kBar1ExpansionROMTag = 0x30U;
enum class Bar1Result { Skipped, Resized, ConsoleMoved, Failed };
static_assert(kBar1ExpansionROMTag == kIOPCIConfigExpansionROMBase);
static bool bar1Reapply(const NVRMOpenAdapter *adapter, bool allowReprogram);
static void bar1RestoreFirmware(IOPCIDevice *gpu, bool forShutdown, bool handedOff);

static IOLock *gBar1Lock = nullptr;
static IOLock *gConsoleAccessLock = nullptr;
static uint32_t gRmConsoleDisableDepth = 0;
static bool gBootConsoleHeld = false;

static bool readBootConsolePhysical(PE_Video *outInfo, uint64_t *outPhysBase) {
    IOPlatformExpert *platform = IOService::getPlatform();
    PE_Video info {};
    if (!platform || platform->getConsoleInfo(&info) != kIOReturnSuccess || info.v_width == 0 || info.v_height == 0) {
        return false;
    }
    // Strip XNU physical-address flag bits (bit 0 set on kPEBaseAddressChange) and reject kernel virtual addresses.
    const uint64_t phys = static_cast<uint64_t>(info.v_baseAddr) & ~3ULL;
    if (phys == 0 || phys >= 0xFFFFFF0000000000ULL) {
        return false;
    }
    info.v_baseAddr = static_cast<unsigned long>(phys);
    if (outInfo) {
        *outInfo = info;
    }
    if (outPhysBase) {
        *outPhysBase = phys;
    }
    return true;
}

struct NVRMPowerWatch {
    IOService *service;
    IONotifier *notifier;
    NVRMPowerWatch *next;
};

struct NVRMPpab {
    uint32_t baseline;
    uint32_t lowerBound;
    uint32_t upperBound;
    int64_t targetTPP;
    uint32_t periodMs;
    uint32_t energyMsr;
    uint32_t energyShift;
    uint32_t prevEnergy;
    uint64_t prevTimeNs;
    uint32_t filtered;
    bool seeded;
    bool msrFaultLogged;
    uint32_t samples[8];
    unsigned nextSample;
};

struct NVRMPlatformPower {
    IOLock *lock;
    thread_call_t call;
    IONotifier *published;
    IONotifier *gpuInterest;
    IOACPIPlatformDevice *gpu;
    NVRMPowerWatch *sources;
    IOACPIPlatformDevice *bus;
    IONotifier *busInterest;
    bool platformDirty;
    thread_call_t ppabCall;
    unsigned ppabPending;
    bool paused;
    NVRMNvpcfState nvpcf;
    NVRMPpab ppab;
    uint32_t lastApplied;
    bool appliedOnce;
    unsigned pending;
    bool stopping;
    bool sourceDirty;
    bool sourceWatchFailed;
    bool statusDirty;
    uint32_t auxiliary;
    uint32_t delivered;
};

namespace NVRMOpenRegistry {

#ifdef DEBUG
bool gDebugLogging = false;
#endif

static IOLock *gRegistryLock = nullptr;
static IOLock *gKernelMapLock = nullptr;
static IOLock *gNvkmsLock = nullptr;
// Serializes registry membership and all hardware transitions, including the global NVKMS barrier.
static IOLock *pmTransitionLock = nullptr;
static NVRMOpenAdapter *gAdapters[kNVRMMaxAdapters] {};
static NVRMOpenAdapter *gQuarantined[kNVRMMaxAdapters] {};
static nv_state_t gControlState {};
static uint32_t gRmRefCount = 0;
static uint32_t gNvkmsRefCount = 0;
static bool gNvkmsStopping = false;
static bool gRuntimeNvkmsPaused = false;
static bool gInitialized = false;
static bool gDisableNvpcf;
enum : uint32_t { SourceAC = 1U, BatteryPresent = 2U, SourceValid = 4U };
static uint32_t gPowerStateBits = SourceAC;
static bool gNotebookChassis;

static bool mobileProfile(const OSData *table) {
    // ACPI FADT, Preferred_PM_Profile is byte 45 starting with revision 2.
    constexpr size_t profileOffset = 45U;
    constexpr uint8_t mobile = 2U;
    if (!table || table->getLength() <= profileOffset)
        return false;
    const auto *bytes = static_cast<const uint8_t *>(table->getBytesNoCopy());
    uint32_t length = 0;
    memcpy(&length, bytes + 4, sizeof(length));
    if (memcmp(bytes, "FACP", 4) || bytes[8] < 2 || length <= profileOffset || length > table->getLength())
        return false;
    uint8_t checksum = 0;
    for (uint32_t i = 0; i < length; ++i)
        checksum += bytes[i];
    return !checksum && bytes[profileOffset] == mobile;
}

bool isNotebookChassis() { return __atomic_load_n(&gNotebookChassis, __ATOMIC_ACQUIRE); }

// ACPI_NOTIFY_POWER_LEVEL_D1 through D5 select auxiliary states P0 through P4.
static constexpr UInt32 kAuxPowerD1 = 0xD1U;
static constexpr UInt32 kAuxPowerD5 = 0xD5U;

static void queuePowerEvent(NVRMPlatformPower *power, uint32_t event = 0, bool platform = false) {
    NVScopedLock guard(power->lock);
    if (power->stopping)
        return;
    if (platform) {
        if (event != PFM_REQ_HNDLR_EVENT_STATUS_CHANGE)
            return;
        power->platformDirty = true;
    } else if (!event)
        power->sourceDirty = true;
    else if (event == PFM_REQ_HNDLR_EVENT_STATUS_CHANGE)
        power->statusDirty = true;
    else if (event >= kAuxPowerD1 && event <= kAuxPowerD5)
        power->auxiliary = event;
    else
        return;
    // A coalesced submission shares the pending invocation's reference.
    if (!thread_call_enter(power->call))
        ++power->pending;
}

static bool powerSourcePublished(void *target, void *, IOService *, IONotifier *) {
    queuePowerEvent(static_cast<NVRMPlatformPower *>(target));
    return true;
}

static IOReturn powerSourceInterest(void *target, void *, UInt32 type, IOService *, void *, vm_size_t) {
    if (type == kIOPMMessageBatteryStatusHasChanged || type == kIOMessageServiceIsTerminated)
        queuePowerEvent(static_cast<NVRMPlatformPower *>(target));
    return kIOReturnSuccess;
}

static IOReturn acpiPowerInterest(void *target, void *, UInt32 type, IOService *provider, void *arg, vm_size_t size) {
    auto *power = static_cast<NVRMPlatformPower *>(target);
    if (type == kIOMessageServiceIsTerminated && provider == power->bus)
        queuePowerEvent(power, PFM_REQ_HNDLR_EVENT_STATUS_CHANGE, true);
    if (type == kIOACPIMessageDeviceNotification && arg && (!size || size == sizeof(UInt32))) {
        UInt32 event = 0;
        memcpy(&event, arg, sizeof(event));
        if (provider == power->gpu) {
            if (event)
                queuePowerEvent(power, event);
        } else if (provider == power->bus)
            queuePowerEvent(power, event, true);
    }
    return kIOReturnSuccess;
}

static void removeSourceWatches(NVRMPlatformPower *power, bool all) {
    auto **link = &power->sources;
    while (auto *watch = *link) {
        if (!all && !watch->service->isInactive()) {
            link = &watch->next;
            continue;
        }
        *link = watch->next;
        watch->notifier->remove();
        watch->service->release();
        IOFree(watch, sizeof(*watch));
    }
}

static void watchPowerSource(NVRMPlatformPower *power, IOService *source) {
    for (auto *watch = power->sources; watch; watch = watch->next)
        if (watch->service == source)
            return;
    auto *watch = static_cast<NVRMPowerWatch *>(IOMallocZero(sizeof(NVRMPowerWatch)));
    if (!watch) {
        power->sourceWatchFailed = true;
        NVRM_LOG("Cannot allocate battery status watch");
        return;
    }
    watch->notifier = source->registerInterest(gIOGeneralInterest, powerSourceInterest, power, nullptr);
    if (!watch->notifier) {
        IOFree(watch, sizeof(*watch));
        power->sourceWatchFailed = true;
        NVRM_LOG("Cannot monitor battery status");
        return;
    }
    source->retain();
    watch->service = source;
    watch->next = power->sources;
    power->sources = watch;
}

static uint32_t refreshPowerSource(NVRMPlatformPower *power = nullptr) {
    if (power)
        removeSourceWatches(power, false);
    auto *match = IOService::serviceMatching("IOPMPowerSource");
    auto *sources = match ? IOService::getMatchingServices(match) : nullptr;
    OSSafeReleaseNULL(match);
    uint32_t bits = SourceAC;
    bool conflicting = false;
    if (sources) {
        while (auto *obj = sources->getNextObject()) {
            auto *source = OSDynamicCast(IOService, obj);
            if (!source || source->isInactive())
                continue;
            if (power)
                watchPowerSource(power, source);
            auto *battery = source->copyProperty(kIOPMPSBatteryInstalledKey);
            const auto *installed = OSDynamicCast(OSBoolean, battery);
            if (installed) {
                if (installed->getValue())
                    bits |= BatteryPresent;
                auto *external = source->copyProperty(kIOPMPSExternalConnectedKey);
                if (auto *ac = OSDynamicCast(OSBoolean, external)) {
                    if (installed->getValue() || (isNotebookChassis() && ac->getValue())) {
                        if ((bits & SourceValid) && bool(bits & SourceAC) != ac->getValue())
                            conflicting = true;
                        bits = (bits & BatteryPresent) | SourceValid | (ac->getValue() ? SourceAC : 0U);
                    }
                } else if (installed->getValue()) {
                    conflicting = true;
                }
                OSSafeReleaseNULL(external);
            }
            OSSafeReleaseNULL(battery);
        }
        sources->release();
    }
    if (conflicting)
        bits = (bits & BatteryPresent) | SourceAC;
    __atomic_store_n(&gPowerStateBits, bits, __ATOMIC_RELEASE);
    return bits;
}

bool queryPowerSource(bool *outAcPlugged, bool *outBatteryPresent) {
    const auto bits = __atomic_load_n(&gPowerStateBits, __ATOMIC_ACQUIRE);
    if (outAcPlugged)
        *outAcPlugged = (bits & SourceAC) != 0;
    if (outBatteryPresent)
        *outBatteryPresent = (bits & BatteryPresent) != 0;
    return (bits & SourceValid) != 0;
}

bool initialize() {
    if (__atomic_load_n(&gInitialized, __ATOMIC_ACQUIRE)) {
        return true;
    }
    // Two providers may start concurrently. Publish exactly one lock before creating shared state.
    IOLock *lock = __atomic_load_n(&gRegistryLock, __ATOMIC_ACQUIRE);
    if (!lock) {
        IOLock *candidate = IOLockAlloc();
        if (!candidate) {
            return false;
        }
        if (__atomic_compare_exchange_n(&gRegistryLock, &lock, candidate, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            lock = candidate;
        } else {
            IOLockFree(candidate);
        }
    }
    NVScopedLock guard(lock);
    if (__atomic_load_n(&gInitialized, __ATOMIC_RELAXED)) {
        return true;
    }
    pmTransitionLock = IOLockAlloc();
    gKernelMapLock = IOLockAlloc();
    gNvkmsLock = IOLockAlloc();
    gBar1Lock = IOLockAlloc();
    gConsoleAccessLock = IOLockAlloc();
    if (!pmTransitionLock ||
        gKernelMapLock == nullptr ||
        gNvkmsLock == nullptr ||
        gBar1Lock == nullptr ||
        gConsoleAccessLock == nullptr) {
        if (pmTransitionLock) {
            IOLockFree(pmTransitionLock);
            pmTransitionLock = nullptr;
        }
        if (gConsoleAccessLock != nullptr) {
            IOLockFree(gConsoleAccessLock);
            gConsoleAccessLock = nullptr;
        }
        if (gBar1Lock != nullptr) {
            IOLockFree(gBar1Lock);
            gBar1Lock = nullptr;
        }
        if (gNvkmsLock != nullptr) {
            IOLockFree(gNvkmsLock);
            gNvkmsLock = nullptr;
        }
        if (gKernelMapLock != nullptr) {
            IOLockFree(gKernelMapLock);
            gKernelMapLock = nullptr;
        }
        return false;
    }
    memset(gAdapters, 0, sizeof(gAdapters));
    memset(&gControlState, 0, sizeof(gControlState));
    gControlState.flags = NV_FLAG_CONTROL;
    gDisableNvpcf = PE_parse_boot_argn("-nvrmnonvpcf", nullptr, 0);

#ifdef DEBUG
    int dbgFlag = 0;
    gDebugLogging = PE_parse_boot_argn("-nvrmdbg", &dbgFlag, sizeof(dbgFlag));
#endif
    __atomic_store_n(&gInitialized, true, __ATOMIC_RELEASE);
    return true;
}

static bool retainGlobalRm() {
    if (!initialize()) {
        return false;
    }
    NVScopedLock pmGuard(pmTransitionLock);
    NVScopedLock guard(gRegistryLock);
    bool ok = true;
    if (gRmRefCount == 0) {
        guard.unlock();
        // RM snapshots notebook identity during global construction, before adapter probe.
        auto *device = findPlatformBus();
        __atomic_store_n(
            &gNotebookChassis, device && mobileProfile(device->getACPITableData("FACP")), __ATOMIC_RELEASE);
        OSSafeReleaseNULL(device);
        refreshPowerSource();
        gControlState.queue = allocWorkQueue();
        ok = gControlState.queue && rm_init_rm(nullptr) != NV_FALSE;
        // Export cleanup walks the control device's event list even for adapter-owned memory.
        if (ok && !rm_init_event_locks(nullptr, &gControlState)) {
            gControlState.event_spinlock = nullptr;
            rm_shutdown_rm(nullptr);
            ok = false;
        }
        if (!ok) {
            closeWorkQueue(gControlState.queue);
            freeWorkQueue(gControlState.queue);
            gControlState.queue = nullptr;
        }
        guard.lock();
    }
    if (ok) {
        gRmRefCount++;
    }
    return ok;
}

static void releaseGlobalRm() {
    if (!gRegistryLock) {
        return;
    }
    NVScopedLock guard(gRegistryLock);
    if (gRmRefCount > 0) {
        gRmRefCount--;
        if (gRmRefCount == 0) {
            guard.unlock();
            closeWorkQueue(gControlState.queue);
            rm_destroy_event_locks(nullptr, &gControlState);
            gControlState.event_spinlock = nullptr;
            rm_shutdown_rm(nullptr);
            freeWorkQueue(gControlState.queue);
            gControlState.queue = nullptr;
        }
    }
}

static bool retainGlobalNvkms() {
    if (!initialize()) {
        return false;
    }
    NVScopedLock guard(gNvkmsLock);
    while (gNvkmsStopping) {
        IOLockSleep(gNvkmsLock, &gNvkmsStopping, THREAD_UNINT);
    }
    if (!gNvkmsRefCount) {
        if (!nvKmsModuleLoad()) {
            return false;
        }
        if (!startNvkmsDispatch()) {
            nvKmsModuleUnload();
            return false;
        }
    }
    ++gNvkmsRefCount;
    return true;
}

static void releaseGlobalNvkms() {
    NVScopedLock guard(gNvkmsLock);
    if (!gNvkmsRefCount || --gNvkmsRefCount) {
        return;
    }
    // Workers need the modeset lock to retire their references.
    gNvkmsStopping = true;
    IOLockWakeup(gNvkmsLock, gNvkmsLock, false);
    guard.unlock();
    stopNvkmsDispatch();
    guard.lock();
    nvKmsModuleUnload();
    gRuntimeNvkmsPaused = false;
    gNvkmsStopping = false;
    IOLockWakeup(gNvkmsLock, &gNvkmsStopping, false);
}

IOLock *getKernelMapLock() { return gKernelMapLock; }

IOLock *getConsoleAccessLock() { return gConsoleAccessLock; }

bool bootConsoleHeldLocked() { return gBootConsoleHeld || gRmConsoleDisableDepth; }

IOLock *getNvkmsLock() { return gNvkmsLock; }

static bool gNvkmsSuspended = false;

bool waitForNvkmsResume(const bool *canceled) {
    while (!gNvkmsStopping && !(canceled && *canceled)) {
        if (!gNvkmsSuspended && !gRuntimeNvkmsPaused) {
            return true;
        }
        IOLockSleep(gNvkmsLock, gNvkmsLock, THREAD_UNINT);
    }
    return false;
}

struct NvKmsKapiDevice *retainNvkmsDeviceLocked(NVRMOpenAdapter *adapter) {
    if (__atomic_load_n(&adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) &&
        !adapter->nvkmsKapiDraining &&
        adapter->nvkmsKapiDevice != nullptr) {
        ++adapter->nvkmsKapiRefCount;
        return adapter->nvkmsKapiDevice;
    }
    return nullptr;
}

struct NvKmsKapiDevice *retainNvkmsDevice(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || adapter->nvkmsDeviceLock == nullptr) {
        return nullptr;
    }
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    auto *dev = retainNvkmsDeviceLocked(adapter);
    IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, s);
    return dev;
}

void releaseNvkmsDevice(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || adapter->nvkmsDeviceLock == nullptr) {
        return;
    }
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    const bool wake = adapter->nvkmsKapiRefCount && --adapter->nvkmsKapiRefCount == 0U && adapter->nvkmsKapiDraining;
    IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, s);
    if (wake) {
        thread_wakeup(&adapter->nvkmsKapiRefCount);
    }
}

static void drainNvkmsDevice(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || adapter->nvkmsDeviceLock == nullptr) {
        return;
    }
    IOInterruptState s = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    adapter->nvkmsKapiDraining = true;
    __atomic_store_n(&adapter->nvkmsKapiReady, false, __ATOMIC_RELEASE);
    while (adapter->nvkmsKapiRefCount) {
        assert_wait(&adapter->nvkmsKapiRefCount, THREAD_UNINT);
        IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, s);
        thread_block(THREAD_CONTINUE_NULL);
        s = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, s);
}

static void markNvkmsDeviceReady(NVRMOpenAdapter *adapter) {
    const auto state = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    __atomic_store_n(&adapter->nvkmsKapiReady, adapter->nvkmsKapiDevice != nullptr, __ATOMIC_RELEASE);
    adapter->nvkmsKapiDraining = false;
    IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, state);
    drainDeferredSurfaces(adapter, adapter->nvkmsKapiDevice);
}

static bool hasNvkmsDevice(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return false;
    }
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    const bool present = (adapter->nvkmsKapiDevice != nullptr);
    IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, s);
    return present;
}

NVRMRuntimePowerPolicy runtimePowerPolicy() {
    if (PE_parse_boot_argn("-nvrmnortd3", nullptr, 0))
        return NVRMRuntimePowerPolicy::Disabled;
    return PE_parse_boot_argn("-nvrmrtd3", nullptr, 0) ? NVRMRuntimePowerPolicy::Fine : NVRMRuntimePowerPolicy::Default;
}

static bool wakeRuntime(NVRMOpenAdapter *adapter, bool handoff);

static bool registerAdapter(NVRMOpenAdapter *adapter) {
    if (!initialize() || !adapter) {
        return false;
    }
    NVScopedLock pmGuard(pmTransitionLock);
    for (auto *peer : gAdapters) {
        if (peer && peer->info.runtimePower && !wakeRuntime(peer, false))
            return false;
    }
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        if (!gAdapters[i] && !gQuarantined[i]) {
            adapter->info.gpuIndex = i;
            gAdapters[i] = adapter;
            return true;
        }
    }
    return false;
}

TelemetryReader::TelemetryReader(NVRMOpenAdapter *adapter) {
    if (!gRegistryLock || !adapter)
        return;
    // Pin the registered adapter before dereferencing the per-adapter lock.
    NVScopedLock guard(gRegistryLock);
    for (auto *registered : gAdapters) {
        if (registered == adapter) {
            ++adapter->rmTelemetryReaders;
            _adapter = adapter;
            guard.unlock();
            IOLockLock(adapter->rmTelemetryLock);
            return;
        }
    }
}

TelemetryReader::~TelemetryReader() {
    if (!_adapter)
        return;
    IOLockUnlock(_adapter->rmTelemetryLock);
    if (rearmIdle)
        nvrm_kpi_runtime_poke_idle(_adapter);
    NVScopedLock guard(gRegistryLock);
    if (!--_adapter->rmTelemetryReaders && gAdapters[_adapter->info.gpuIndex] != _adapter)
        IOLockWakeup(gRegistryLock, &_adapter->rmTelemetryReaders, true);
}

static bool pinRuntimeAdapter(NVRMOpenAdapter *adapter, bool allowStopping) {
    if (!adapter || !gRegistryLock)
        return false;
    NVScopedLock guard(gRegistryLock);
    for (auto *registered : gAdapters) {
        if (registered != adapter)
            continue;
        if (!allowStopping && (adapter->stopping || __atomic_load_n(&adapter->nv.is_shutdown, __ATOMIC_ACQUIRE)))
            return false;
        ++adapter->runtimeApiActive;
        return true;
    }
    return false;
}

static void unpinRuntimeAdapter(NVRMOpenAdapter *adapter) {
    NVScopedLock guard(gRegistryLock);
    if (!--adapter->runtimeApiActive)
        IOLockWakeup(gRegistryLock, &adapter->runtimeApiActive, false);
}

RuntimeAdapterPin::RuntimeAdapterPin(NVRMOpenAdapter *adapter, bool allowStopping)
    : _adapter(pinRuntimeAdapter(adapter, allowStopping) ? adapter : nullptr) {}

RuntimeAdapterPin::~RuntimeAdapterPin() {
    if (_adapter)
        unpinRuntimeAdapter(_adapter);
}

static void unregisterAdapter(NVRMOpenAdapter *adapter, NVScopedLock &pmGuard) {
    if (!gRegistryLock || !adapter) {
        return;
    }
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        if (gAdapters[i] == adapter) {
            gAdapters[i] = nullptr;
            if (!adapter->runtimeApiActive && !adapter->rmTelemetryReaders)
                return;
            // PM readers also walk gAdapters. Drop the transition lock only after removal.
            pmGuard.unlock();
            while (adapter->runtimeApiActive)
                IOLockSleep(gRegistryLock, &adapter->runtimeApiActive, THREAD_UNINT);
            while (adapter->rmTelemetryReaders)
                IOLockSleep(gRegistryLock, &adapter->rmTelemetryReaders, THREAD_UNINT);
            guard.unlock();
            pmGuard.lock();
            break;
        }
    }
}

NVRMOpenAdapter *findByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func) {
    if (!gRegistryLock) {
        return nullptr;
    }
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        NVRMOpenAdapter *a = gAdapters[i];
        if (a &&
            a->info.pciDomain == domain &&
            a->info.pciBus == bus &&
            a->info.pciDevice == dev &&
            a->info.pciFunction == func) {
            return a;
        }
    }
    return nullptr;
}

IOPCIDevice *findPciDeviceByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func) {
    if (domain != 0 || !gRegistryLock) {
        return nullptr;
    }

    IOPCIDevice *roots[kNVRMMaxAdapters] {};
    uint32_t rootCount = 0;
    {
        NVScopedLock guard(gRegistryLock);
        for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
            NVRMOpenAdapter *a = gAdapters[i];
            if (!a || !a->pciDevice || a->pciDevice->isInactive()) {
                continue;
            }
            if (a->info.pciDomain == domain &&
                a->info.pciBus == bus &&
                a->info.pciDevice == dev &&
                a->info.pciFunction == func) {
                return a->pciDevice;
            }
            roots[rootCount++] = a->pciDevice;
        }
    }

    const auto matches = [bus, dev, func](IOPCIDevice *pci) {
        return pci &&
               pci->getBusNumber() == bus &&
               pci->getDeviceNumber() == dev &&
               pci->getFunctionNumber() == func &&
               !pci->isInactive();
    };
    const auto findIn = [&matches](OSIterator *it) -> IOPCIDevice * {
        if (!it) {
            return nullptr;
        }
        IOPCIDevice *found = nullptr;
        while (OSObject *obj = it->getNextObject()) {
            auto *pci = OSDynamicCast(IOPCIDevice, obj);
            if (matches(pci)) {
                found = pci;
                break;
            }
        }
        it->release();
        return found;
    };
    for (uint32_t i = 0; i < rootCount; ++i) {
        for (IORegistryEntry *cur = roots[i]->getParentEntry(gIOServicePlane); cur;
             cur = cur->getParentEntry(gIOServicePlane)) {
            auto *bridge = OSDynamicCast(IOPCIDevice, cur);
            if (matches(bridge)) {
                return bridge;
            }
            if (auto *child = findIn(cur->getChildIterator(gIOServicePlane))) {
                return child;
            }
        }
    }

    // The host bridge and chipset can be under a different PCI root from every registered GPU.
    OSDictionary *match = IOService::serviceMatching("IOPCIDevice");
    OSIterator *it = match ? IOService::getMatchingServices(match) : nullptr;
    OSSafeReleaseNULL(match);
    return findIn(it);
}

static BootConsole classifyBootConsole(const NVRMOpenAdapter *adapter) {
    BootConsole console {};
    auto &info = console.video;
    uint64_t phys = 0;
    if (!readBootConsolePhysical(&info, &phys))
        return console;
    console.kind = BootConsole::Kind::Foreign;
    if (adapter->pciSubClass ||
        info.v_width > UINT32_MAX ||
        info.v_height > UINT32_MAX ||
        !info.v_depth ||
        info.v_depth > 32 ||
        !info.v_rowBytes ||
        info.v_rowBytes > UINT32_MAX ||
        info.v_width * info.v_depth > info.v_rowBytes * 8ULL)
        return console;
    const auto &fb = adapter->nv.bars[NV_GPU_BAR_INDEX_FB];
    const auto &imem = adapter->nv.bars[NV_GPU_BAR_INDEX_IMEM];
    constexpr uint64_t kLegacyVbiosConsoleOffset = 16ULL << 20;
    const uint64_t bytes = info.v_rowBytes * info.v_height;
    const auto fits = [phys, bytes](const auto &bar) {
        return bar.cpu_address &&
               phys >= bar.cpu_address &&
               bytes <= bar.size &&
               phys - bar.cpu_address <= bar.size - bytes &&
               bytes - 1 <= UINT64_MAX - phys;
    };
    if (fits(fb)) {
        console.kind = phys == fb.cpu_address ? BootConsole::Kind::EfiBar1Base : BootConsole::Kind::InteriorBar1;
    } else if (fits(imem) && phys - imem.cpu_address == kLegacyVbiosConsoleOffset) {
        console.kind = BootConsole::Kind::LegacyVbiosBar2;
    }
    if (console.owned())
        console.bytes = bytes;
    return console;
}

#ifdef DEBUG
void publishDisplayMask(NVRMOpenAdapter *adapter, uint32_t index, bool connected) {
    if (!gDebugLogging || !adapter->pciDevice) {
        return;
    }
    const auto bit = static_cast<uint8_t>(1U << index);
    if (connected) {
        __atomic_fetch_or(&adapter->displayConnectedMask, bit, __ATOMIC_RELEASE);
    } else {
        __atomic_fetch_and(&adapter->displayConnectedMask, static_cast<uint8_t>(~bit), __ATOMIC_RELEASE);
    }
    // Registry writes from different heads can finish out of order.
    uint8_t mask;
    do {
        mask = __atomic_load_n(&adapter->displayConnectedMask, __ATOMIC_ACQUIRE);
        adapter->pciDevice->setProperty("NVDisplayConnectedMask", static_cast<uint64_t>(mask), 32);
    } while (mask != __atomic_load_n(&adapter->displayConnectedMask, __ATOMIC_ACQUIRE));
}
#endif

static bool anyAdapterOwnsBootConsole() {
    if (!gRegistryLock) {
        return false;
    }
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        NVRMOpenAdapter *a = gAdapters[i];
        if (a != nullptr && a->bootConsole.owned()) {
            return true;
        }
    }
    return false;
}

static bool isBootConsoleHandedOff() {
    if (!gRegistryLock) {
        return false;
    }
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        NVRMOpenAdapter *a = gAdapters[i];
        if (a != nullptr &&
            a->bootConsole.owned() &&
            (__atomic_load_n(&a->consoleDisabled, __ATOMIC_ACQUIRE) ||
             __atomic_load_n(&a->nv.is_shutdown, __ATOMIC_ACQUIRE) != NV_FALSE)) {
            return true;
        }
    }
    return false;
}

bool disableBootConsoleForRm() {
    if (!gConsoleAccessLock) {
        return false;
    }
    NVScopedLock guard(gConsoleAccessLock);
    if (gBootConsoleHeld || !anyAdapterOwnsBootConsole() || isBootConsoleHandedOff()) {
        return false;
    }
    if (gRmConsoleDisableDepth++ == 0) {
        if (IOPlatformExpert *platform = IOService::getPlatform()) {
            (void)platform->setConsoleInfo(nullptr, kPEDisableScreen);
        }
        return true;
    }
    return false;
}

void enableBootConsoleForRm() {
    if (!gConsoleAccessLock) {
        return;
    }
    NVScopedLock guard(gConsoleAccessLock);
    if (gRmConsoleDisableDepth == 0) {
        return;
    }
    if (--gRmConsoleDisableDepth == 0 && !gBootConsoleHeld && !isBootConsoleHandedOff()) {
        if (IOPlatformExpert *platform = IOService::getPlatform()) {
            (void)platform->setConsoleInfo(nullptr, kPEEnableScreen);
        }
    }
}

NVRMOpenAdapter *findByIndex(uint32_t index) {
    if (!gRegistryLock || index >= kNVRMMaxAdapters) {
        return nullptr;
    }
    NVScopedLock guard(gRegistryLock);
    return gAdapters[index];
}

NVRMOpenAdapter *findByGpuId(uint32_t gpuId) {
    if (!gRegistryLock) {
        return nullptr;
    }
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        if (gAdapters[i] && gAdapters[i]->nv.gpu_id == gpuId) {
            return gAdapters[i];
        }
    }
    return nullptr;
}

uint32_t enumerateAdapters(nv_gpu_info_t *outInfo, uint32_t maxEntries) {
    if (!gRegistryLock || !outInfo || maxEntries == 0) {
        return 0;
    }
    uint32_t count = 0;
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters && count < maxEntries; ++i) {
        NVRMOpenAdapter *a = gAdapters[i];
        if (!a) {
            continue;
        }
        memset(&outInfo[count], 0, sizeof(nv_gpu_info_t));
        outInfo[count].gpu_id = a->nv.gpu_id;
        outInfo[count].pci_info.domain = a->nv.pci_info.domain;
        outInfo[count].pci_info.bus = a->nv.pci_info.bus;
        outInfo[count].pci_info.slot = a->nv.pci_info.slot;
        outInfo[count].pci_info.function = a->nv.pci_info.function;
        outInfo[count].needs_numa_setup = NV_FALSE;
        outInfo[count].is_soc_disp = NV_FALSE;
        outInfo[count].os_device_ptr = a->pciDevice;
        count++;
    }
    return count;
}

nv_state_t *getControlState() {
    initialize();
    return &gControlState;
}

static bool identifyGpu(uint32_t pmcBoot0, uint32_t pmcBoot42, NVRMGpuInfo &info) {
    // BOOT_42 carries the full chip ID. Keep BOOT_0 available independently for existing registry clients.
    const bool hasBoot42 = pmcBoot42 != 0 && pmcBoot42 != UINT32_MAX;
    const bool hasBoot0 = pmcBoot0 != 0 && pmcBoot0 != UINT32_MAX;
    if (!hasBoot42 && !hasBoot0)
        return false;
    const uint16_t chipset = hasBoot42 ? (pmcBoot42 >> 20) & 0x3ffu : (pmcBoot0 >> 20) & 0x1ffu;
    const auto *profile = nv_gpu_profile_for_chipset(chipset);
    if (!profile)
        return false;

    info.pmcBoot0 = hasBoot0 ? pmcBoot0 : pmcBoot42;
    info.chipset = chipset;
    const uint16_t arch = chipset >> 4;
    info.arch = arch == 0x1a ? NVRM_ARCH_BLACKWELL : static_cast<NVRMGpuArch>(arch);
    info.smVersion = profile->sm;
    info.classes.clsGpfifo = profile->classes.gpfifo;
    info.classes.clsUsermode = profile->classes.usermode;
    info.classes.clsEng3D = profile->classes.eng3d;
    info.classes.clsCompute = profile->classes.compute;
    info.classes.clsCopy = profile->classes.copy;
    info.classes.clsDisplay = profile->classes.display;
    snprintf(info.chipName,
             sizeof(info.chipName),
             "NVIDIA %s (0x%04X, SM%u)",
             profile->family,
             info.pciDeviceId,
             profile->sm);
    return true;
}

void notifyAdapterEvents(NVRMOpenAdapter *adapter, uint32_t engineMask) {
    if (adapter == nullptr || adapter->eventLock == nullptr) {
        return;
    }
    auto state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    for (auto &slot : adapter->eventSlots) {
        if (!slot.callback || slot.draining)
            continue;
        ++slot.dispatches;
        IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
        slot.callback(slot.context, engineMask);
        state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
        if (!--slot.dispatches && slot.draining)
            thread_wakeup(&slot.dispatches);
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
    if (!(engineMask & NVRM_EVENT_MASK_FIFO_COMPLETE))
        return;
    // The interrupt filter cannot take the registry mutex. Defer the poke to its workloop.
    if (os_is_isr()) {
        if (__atomic_load_n(&adapter->runtime.idleRetryPending, __ATOMIC_ACQUIRE))
            __atomic_store_n(&adapter->runtime.idlePokeFromInterrupt, true, __ATOMIC_RELEASE);
    } else {
        nvrm_kpi_runtime_poke_idle(adapter);
    }
}

void nvkmsNotifyHeadEvent(NVRMOpenAdapter *adapter, uint32_t headIndex, uint32_t eventType, uint64_t data) {
    if (adapter == nullptr || adapter->eventLock == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return;
    }
    auto &head = adapter->heads[headIndex];
    OSObject *owner = nullptr;
    if (eventType == NVRM_DISPLAY_EVENT_MODESET && adapter->displayFlipLock) {
        NVScopedLock guard(adapter->displayFlipLock);
        if (head.flip.submitted <= data) {
            owner = head.readerOwner;
            head.readerOwner = nullptr;
        }
    }
    IOInterruptState state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    const auto cb = head.headEventCb;
    void *ctx = head.headEventCtx;
    if (cb) {
        ++head.headEventRefs;
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
    if (cb) {
        cb(ctx, headIndex, eventType, data);
        state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
        const bool wake = --head.headEventRefs == 0 && !head.headEventCb;
        IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
        if (wake) {
            thread_wakeup(&head.headEventRefs);
        }
    }
    // The last release may unregister this callback and wait for all dispatches.
    OSSafeReleaseNULL(owner);
}

static bool anyAdapterSuspended() {
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        auto *adapter = gAdapters[i];
        if (gQuarantined[i] || (adapter && __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE))) {
            return true;
        }
    }
    return false;
}

static void suspendDisplays() {
    if (gNvkmsSuspended) {
        return;
    }
    // The first NVKMS suspend shuts down every EVO device, irrespective of the supplied GPU ID.
    bool active = false;
    for (auto *adapter : gAdapters) {
        if (!adapter || !hasNvkmsDevice(adapter)) {
            continue;
        }
        // A peer that never enters RM suspend retains its VRAM through the global display barrier.
        if (!adapter->suspended)
            adapter->vramPreserved = true;
        active = true;
        stopNvkmsEvents(adapter->nvkmsKapiDevice, false);
        drainNvkmsDevice(adapter);
        finishNvkmsPreflight(adapter->nvkmsKapiDevice);
        NVDADisplayFramebuffer *heads[NVKMS_KAPI_MAX_HEADS] {};
        NVDADisplayFramebuffer::retainFramebuffers(adapter, heads);
        for (auto *fb : heads) {
            if (fb) {
                fb->suspendDisplay();
                fb->release();
            }
        }
    }
    if (!active) {
        return;
    }
    nvKmsKapiSuspendResume(NV_TRUE);
    {
        NVScopedLock guard(gNvkmsLock);
        gNvkmsSuspended = true;
        nvKmsSuspend(0);
    }
    for (auto *adapter : gAdapters) {
        if (!adapter || !hasNvkmsDevice(adapter)) {
            continue;
        }
        const auto hwHeads = __atomic_load_n(&adapter->numHwHeads, __ATOMIC_ACQUIRE);
        for (uint32_t h = 0; h < hwHeads; ++h) {
            NVScopedLock guard(adapter->displayFlipLock);
            auto &head = adapter->heads[h];
            head.invalidateHardware();
            const auto seq = head.flip.submitted;
            guard.unlock();
            nvkmsNotifyHeadEvent(adapter, h, NVRM_DISPLAY_EVENT_MODESET, seq);
        }
    }
}

static bool validateResumedDisplayResources(NVRMOpenAdapter *adapter) {
    if (!adapter->numHwHeads)
        return true;
    auto *info = static_cast<NvKmsKapiDeviceResourcesInfo *>(IOMallocZero(sizeof(NvKmsKapiDeviceResourcesInfo)));
    if (!info)
        return false;
    const bool restored = adapter->nvkmsOwnerHeld &&
                          adapter->nvkmsKapiTable.getDeviceResourcesInfo(adapter->nvkmsKapiDevice, info) &&
                          info->numHeads == adapter->numHwHeads;
    IOFree(info, sizeof(*info));
    return restored;
}

static IOReturn displayResumeStatus(NVRMOpenAdapter *adapter) {
    if (gNvkmsSuspended || !hasNvkmsDevice(adapter))
        return kIOReturnSuccess;
    if (!__atomic_load_n(&adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE))
        return kIOReturnIOError;
    NVScopedLock flip(adapter->displayFlipLock);
    for (const auto &head : adapter->heads) {
        if (head.replayFailed)
            return kIOReturnIOError;
    }
    return kIOReturnSuccess;
}

static IOReturn resumeDisplays(NVScopedLock &pmGuard, NVRMOpenAdapter *requester = nullptr) {
    if (!gNvkmsSuspended) {
        return kIOReturnSuccess;
    }
    // The final resume allocates a core channel on every remaining device, including failed peers.
    for (auto *adapter : gAdapters) {
        if (adapter && adapter->suspended && hasNvkmsDevice(adapter)) {
            return kIOReturnSuccess;
        }
    }
    {
        NVScopedLock guard(gNvkmsLock);
        nvKmsResume(0);
        gNvkmsSuspended = false;
        IOLockWakeup(gNvkmsLock, gNvkmsLock, false);
    }
    nvKmsKapiSuspendResume(NV_FALSE);

    NVDADisplayFramebuffer *heads[kNVRMMaxAdapters * NVKMS_KAPI_MAX_HEADS] {};
    uint32_t count = 0;
    for (auto *adapter : gAdapters) {
        if (!adapter || !hasNvkmsDevice(adapter)) {
            continue;
        }
        if (!validateResumedDisplayResources(adapter)) {
            NVScopedLock guard(adapter->displayFlipLock);
            for (auto &head : adapter->heads)
                head.restoreStorage(false);
            NVRM_LOG("NVKMS resource query failed on GPU %u, keeping display offline", adapter->info.gpuIndex);
            continue;
        }
        drainScanoutBackings(adapter, adapter->nvkmsKapiDevice);
        ++adapter->surfaceGeneration;
        for (auto &head : adapter->heads) {
            head.restoreViews(adapter);
            if (auto *fb = head.framebuffer) {
                fb->retain();
                heads[count++] = fb;
            }
        }
        markNvkmsDeviceReady(adapter);
        resumeNvkmsEvents(adapter->nvkmsKapiDevice);
    }
    pmGuard.unlock();
    // A sibling may already have received its On request while the other PCI devices were asleep.
    for (uint32_t i = 0; i < count; ++i) {
        const auto rc = heads[i]->handleSystemWake();
        if (rc != kIOReturnSuccess) {
            NVRM_LOG("Display wake recommit failed (0x%x)", rc);
        }
        heads[i]->release();
    }
    if (!requester)
        return kIOReturnSuccess;
    pmGuard.lock();
    for (auto *adapter : gAdapters) {
        if (adapter == requester)
            return displayResumeStatus(adapter);
    }
    return kIOReturnNotReady;
}

static void suspendClientReleases(NVRMOpenAdapter *adapter) {
    RmReleaseGuard releases(adapter);
    NVScopedLock aperture(adapter->bar1MapLock);
    __atomic_store_n(&adapter->suspended, true, __ATOMIC_RELEASE);
}

IOACPIPlatformDevice *copyNpcfDevice(NVRMOpenAdapter *adapter) {
    if (adapter->info.gpuIndex != 0)
        return nullptr;
    {
        NVScopedLock guard(gRegistryLock);
        auto *power = adapter->platformPower;
        if (power && power->bus) {
            power->bus->retain();
            return power->bus;
        }
    }
    return findNpcfDevice();
}

static void pausePpab(NVRMPlatformPower *power) {
    NVScopedLock guard(power->lock);
    power->paused = true;
    if (power->ppabCall && thread_call_cancel(power->ppabCall))
        --power->ppabPending;
    while (power->ppabPending)
        IOLockSleep(power->lock, &power->ppabPending, THREAD_UNINT);
}

static bool applyPowerLimit(NVRMOpenAdapter *adapter, uint32_t limitmW) {
    auto *power = adapter->platformPower;
    if (power->appliedOnce && power->lastApplied == limitmW)
        return true;
    const auto status = rmSetPowerPolicyLimit(adapter, limitmW);
    if (status != NV_OK) {
        NVRM_LOG("GPU %u NVPCF limit %u mW failed (0x%x)", adapter->info.gpuIndex, limitmW, status);
        return false;
    }
    power->lastApplied = limitmW;
    power->appliedOnce = true;
    return true;
}

static void restorePowerLimit(NVRMOpenAdapter *adapter) {
    auto *power = adapter->platformPower;
    if (!power->appliedOnce)
        return;
    const auto status = rmSetPowerPolicyLimit(adapter, adapter->powerLimits.defaultmW);
    if (status == NV_OK)
        power->appliedOnce = false;
    else
        NVRM_LOG("GPU %u NVPCF default restore failed (0x%x)", adapter->info.gpuIndex, status);
}

static void quiesceAdapter(NVRMOpenAdapter *adapter, bool system = true) {
    if (adapter->platformPower) {
        pausePpab(adapter->platformPower);
        restorePowerLimit(adapter);
    }
    if (system) {
        NVScopedLock guard(adapter->pmHookLock);
        if (adapter->preSuspendHook) {
            adapter->preSuspendHook(adapter->pmHookContext);
        }
    }
    suspendClientReleases(adapter);
    {
        NVScopedLock bus(adapter->displayI2cLock);
    }
    {
        NVScopedLock telemetry(adapter->rmTelemetryLock);
        adapter->rmLiveTelemetryNs = 0;
    }
    if (adapter->rcTimer) {
        adapter->workLoop->runAction(
            [](OSObject *owner, void *, void *, void *, void *) -> IOReturn {
                static_cast<IOTimerEventSource *>(owner)->cancelTimeout();
                return kIOReturnSuccess;
            },
            adapter->rcTimer);
    }
}

static void disableInterrupts(NVRMOpenAdapter *adapter) {
    // Join any running bottom half before returning to the PCI power plane.
    adapter->workLoop->runAction(
        [](OSObject *, void *context, void *, void *, void *) -> IOReturn {
            auto *device = static_cast<NVRMOpenAdapter *>(context);
            for (uint32_t i = 0; i < device->intrCount; ++i) {
                device->intrSources[i]->disable();
            }
            return kIOReturnSuccess;
        },
        nullptr,
        adapter);
}

static bool restartClientChannels(NVRMOpenAdapter *adapter, bool restart = true) {
    // Retire translations closed during sleep before restarting FIFO.
    RmReleaseGuard releases(adapter);
    if (!drainClientUnmaps(adapter))
        return false;
    const NV_STATUS status = restart ? rm_restart_user_channels(nullptr, &adapter->nv) : NV_OK;
    if (status != NV_OK) {
        NVRM_LOG("RM channel restart failed (0x%x)", status);
        return false;
    }
    {
        NVScopedLock mappings(adapter->mmapLock);
        NVScopedLock guard(adapter->runtime.lock);
        if (!restart && adapter->runtime.systemTakeover)
            return true;
        adapter->allMappingsRevoked = false;
        adapter->safeToMmap = true;
        __atomic_store_n(&adapter->suspended, false, __ATOMIC_RELEASE);
    }
    drainClientReleases(adapter);
    return true;
}

static void enableInterrupts(NVRMOpenAdapter *adapter) {
    pauseWorkQueue(adapter->workQueue, false);
    for (uint32_t i = 0; i < adapter->intrCount; ++i)
        adapter->intrSources[i]->enable();
}

static bool restorePci(NVRMOpenAdapter *adapter, bool allowReprogram, bool firewall) {
    if (!bar1Reapply(adapter, allowReprogram)) {
        NVRM_LOG("GPU %u: PCI configuration invalid after wake", adapter->info.gpuIndex);
        return false;
    }
    const auto &pci = adapter->nv.pci_info;
    if (firewall &&
        !rm_wait_for_bar_firewall(
            nullptr, pci.domain, pci.bus, pci.slot, pci.function, pci.device_id, adapter->nv.subsystem_id)) {
        NVRM_LOG("GPU %u: BAR firewall unavailable after wake", adapter->info.gpuIndex);
        return false;
    }
    return true;
}

static void replayPowerEvents(NVRMOpenAdapter *adapter) {
    if (adapter->platformPower)
        adapter->platformPower->delivered = 0;
    for (auto *peer : gAdapters)
        if (peer && peer->platformPower && !peer->suspended)
            queuePowerEvent(peer->platformPower);
}

static bool runtimeResources(IOPCIDevice *pci) {
    auto *bridge = pci->getParentEntry(gIOServicePlane);
    auto *port = bridge ? OSDynamicCast(IOPCIDevice, bridge->getParentEntry(gIOServicePlane)) : nullptr;
    if (!port || pci->getFunctionNumber() || !pciInD0(pci))
        return false;
    IORegistryEntry *parents[] {bridge, port};
    for (auto *entry : parents) {
        if (entry->getProperty("IOPCIHotPlug") &&
            !entry->getProperty("IOPCILinkChange") &&
            !entry->getProperty("IOPCITunnelLinkChange"))
            return false;
    }
    IOPCIAddressSpace address {};
    address.s.busNum = pci->getBusNumber();
    address.s.deviceNum = pci->getDeviceNumber();
    constexpr unsigned kFunctionsPerDevice = 8;
    for (unsigned fn = 1; fn < kFunctionsPerDevice; ++fn) {
        address.s.functionNum = fn;
        if (pci->configRead32(address, kIOPCIConfigVendorID) != UINT32_MAX)
            return false;
    }
    auto *gpu = findPciAcpiDevice(pci);
    if (!gpu)
        return false;
    const bool methods =
        gpu->validateObject("_PS3") == kIOReturnSuccess && gpu->validateObject("_PS0") == kIOReturnSuccess;
    bool pr3 = gpu->validateObject("_PR3") == kIOReturnSuccess;
    gpu->release();
    if (methods && !pr3) {
        auto *parent = findPciAcpiDevice(port);
        pr3 = parent && parent->validateObject("_PR3") == kIOReturnSuccess;
        OSSafeReleaseNULL(parent);
    }
    return methods && pr3;
}

static bool runtimeEligible(NVRMOpenAdapter *adapter) {
    if (!adapter->runtime.timer ||
        __atomic_load_n(&adapter->nanoTimerFailed, __ATOMIC_ACQUIRE) ||
        !__atomic_load_n(&adapter->runtime.allowed, __ATOMIC_ACQUIRE) ||
        !adapter->mobileConfig ||
        adapter->bootConsole.owned() ||
        adapter->nv.console_device ||
        adapter->nv.is_pm_unsupported ||
        adapter->info.displayCapability != NVRM_DISPLAYLESS ||
        adapter->numHwHeads ||
        !adapter->nvopDynamicPowerCap ||
        !adapter->nvopDriverCfgOwner ||
        (adapter->nv.flags & (NV_FLAG_PASSTHRU | NV_FLAG_TRIGGER_FLR)))
        return false;
    for (unsigned i = 0; i < kNVRMMaxAdapters; ++i)
        if (gQuarantined[i] || (gAdapters[i] && gAdapters[i] != adapter))
            return false;
    if (!runtimeResources(adapter->pciDevice))
        return false;
    nv_power_info_t info {};
    rm_get_power_info(nullptr, &adapter->nv, &info);
    return info.dynamic_power_status &&
           !strcmp(info.dynamic_power_status, "Enabled (fine-grained)") &&
           info.gcoff_support &&
           !strcmp(info.gcoff_support, "Supported");
}

static void clearIdleRetry(NVRMRuntimePower &power) {
    __atomic_store_n(&power.idleRetryPending, false, __ATOMIC_RELEASE);
    power.idleRetryLatched = false;
}

static void scheduleIdle(NVRMRuntimePower &power, bool grace) {
    if (!power.enabled ||
        power.disabled ||
        power.systemTakeover ||
        power.demandRefs ||
        !__atomic_load_n(&power.allowed, __ATOMIC_ACQUIRE))
        return;
    if (grace) {
        constexpr unsigned kIdleSeconds = 5;
        ++power.generation;
        power.expired = false;
        clock_interval_to_deadline(kIdleSeconds, kSecondScale, &power.deadline);
    }
    clearIdleRetry(power);
    if (!thread_call_enter_delayed(power.timer, power.deadline))
        ++power.calls;
}

static void retryIdle(NVRMRuntimePower &power) {
    if (!power.enabled || power.disabled || power.systemTakeover || !power.idleRetryPending)
        return;
    if (power.state == NVRMRuntimePower::Active && !power.demandRefs && !power.passiveRefs)
        scheduleIdle(power, false);
    else if ((power.state == NVRMRuntimePower::Active && !power.demandRefs && power.passiveRefs) ||
             power.state == NVRMRuntimePower::Idle ||
             power.state == NVRMRuntimePower::Entering ||
             power.state == NVRMRuntimePower::Waking)
        power.idleRetryLatched = true;
}

// RM can hold both its power mutex and mmapLock. Only the worker may enter the PM transition.
void runtimeIdle(NVRMOpenAdapter *adapter) {
    if (!adapter || !adapter->runtime.timer)
        return;
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    if (power.rmVotes && !--power.rmVotes && power.state == NVRMRuntimePower::Idle) {
        NVRM_DBG("GPU %u: RM indicated idle", adapter->info.gpuIndex);
        scheduleIdle(power, false);
    }
}

NV_STATUS runtimeBusy(NVRMOpenAdapter *adapter, bool holdoff) {
    if (!adapter || !adapter->runtime.timer)
        return NV_OK;
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    if (!holdoff &&
        power.state != NVRMRuntimePower::Active &&
        power.state != NVRMRuntimePower::Idle &&
        power.transitionOwner != current_thread())
        return NV_ERR_INVALID_STATE;
    ++power.rmVotes;
    return NV_OK;
}

void allowRuntimeSuspend(NVRMOpenAdapter *adapter, bool allow) {
    if (adapter)
        __atomic_store_n(&adapter->runtime.allowed, allow, __ATOMIC_RELEASE);
}

static void disableRuntime(NVRMOpenAdapter *adapter) {
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    if (power.disabled)
        return;
    power.disabled = true;
    clearIdleRetry(power);
    // A wake failure can disable RTD3 outside the idle worker.
    if (power.enabled && !power.stopping && !power.calls && !thread_call_enter(power.timer))
        ++power.calls;
    guard.unlock();
    adapter->pciDevice->setProperty("NVRuntimePower", kOSBooleanFalse);
}

static bool quarantine(NVRMOpenAdapter *adapter, const char *reason) {
    disableInterrupts(adapter);
    suspendClientReleases(adapter);
    {
        NVScopedLock mappings(adapter->mmapLock);
        adapter->safeToMmap = false;
        adapter->allMappingsRevoked = true;
    }
    pauseWorkQueue(adapter->workQueue, true);
    disableRuntime(adapter);
    NVScopedLock guard(adapter->runtime.lock);
    adapter->runtime.state = NVRMRuntimePower::Quarantined;
    adapter->runtime.transitionOwner = nullptr;
    guard.unlock();
    NVRM_LOG("GPU %u: %s, quarantined until reboot", adapter->info.gpuIndex, reason);
    return false;
}

static void pauseRuntimeTimers(bool pause) {
    NVScopedLock guard(gNvkmsLock);
    gRuntimeNvkmsPaused = pause;
    if (!pause)
        IOLockWakeup(gNvkmsLock, gNvkmsLock, false);
}

static bool finishRuntimeWake(NVRMOpenAdapter *adapter, bool handoff) {
    auto &power = adapter->runtime;
    if (!setReadbackMapped(adapter, true))
        return quarantine(adapter, "RTD3 BAR1 readback restore failed");
    NVScopedLock guard(power.lock);
    handoff |= power.systemTakeover;
    guard.unlock();
    if (!handoff) {
        if (!restartClientChannels(adapter, false))
            return quarantine(adapter, "RTD3 deferred unmap failed");
        if (!adapter->suspended) {
            markNvkmsDeviceReady(adapter);
            resumeNvkmsEvents(adapter->nvkmsKapiDevice);
            if (adapter->nv.rc_timer_enabled && adapter->rcTimer)
                adapter->rcTimer->setTimeout(1, kSecondScale);
            replayPowerEvents(adapter);
        }
    }
    pauseRuntimeTimers(false);
    NVScopedLock mappings(adapter->mmapLock);
    guard.lock();
    if (!adapter->suspended && !power.systemTakeover)
        nv_set_safe_to_mmap_locked(&adapter->nv, NV_TRUE);
    power.state = NVRMRuntimePower::Active;
    power.transitionOwner = nullptr;
    if (power.idleRetryLatched)
        retryIdle(power);
    else if (!power.idleRetryPending)
        scheduleIdle(power, true);
    return true;
}

static bool wakeRuntime(NVRMOpenAdapter *adapter, bool handoff) {
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    if (power.state == NVRMRuntimePower::Active)
        return true;
    if (power.state == NVRMRuntimePower::Quarantined)
        return false;
    const bool exitRm = power.rmEntered;
    power.state = NVRMRuntimePower::Waking;
    power.transitionOwner = current_thread();
    guard.unlock();

    if (power.nvopPowerDownArmed) {
        auto *pci = adapter->pciDevice;
        if (power.pciDozeAttempted) {
            power.pciDozeAttempted = false;
            const auto result = pci->restoreDeviceState();
            if (result != kIOReturnSuccess)
                NVRM_LOG("GPU %u: PCI restore returned 0x%x, checking hardware", adapter->info.gpuIndex, result);
        }
        const auto policy = pci->enablePCIPowerManagement(kPCIPMCSPowerStateD0);
        if (!setNvopPowerDown(adapter, false))
            return quarantine(adapter, "RTD3 firmware disarm failed");
        power.nvopPowerDownArmed = false;
        if (policy != kIOReturnSuccess || !restorePci(adapter, true, true))
            return quarantine(adapter, "RTD3 PCI restore failed");
    }
    if (exitRm) {
        if (power.gcoff)
            enableInterrupts(adapter);
        refreshPowerSource();
        NvBool retry = NV_FALSE;
        if (rm_transition_dynamic_power(nullptr, &adapter->nv, NV_FALSE, &retry) != NV_OK ||
            retry ||
            (adapter->nv.flags & NV_FLAG_TRIGGER_FLR))
            return quarantine(adapter, "RTD3 RM exit failed");
        power.rmEntered = false;
        power.gcoff = false;
    }
    if (rm_ref_dynamic_power(nullptr, &adapter->nv, NV_DYNAMIC_PM_COARSE) != NV_OK)
        return quarantine(adapter, "RTD3 coarse reference failed");
    if (exitRm && rmReadCurrentPstate(adapter) != NV_OK)
        return quarantine(adapter, "RTD3 GSP health check failed");
    if (exitRm)
        NVRM_DBG("GPU %u: RTD3 restored D0 and GSP responds", adapter->info.gpuIndex);
    return finishRuntimeWake(adapter, handoff);
}

static void retryRuntimeOnce(NVRMRuntimePower &power) {
    NVScopedLock guard(power.lock);
    if (power.demandRefs || power.systemTakeover)
        return;
    if (power.rmRetryUsed) {
        __atomic_store_n(&power.idleRetryPending, true, __ATOMIC_RELEASE);
        return;
    }
    power.rmRetryUsed = true;
    clearIdleRetry(power);
}

static void tryRuntimeSleep(NVRMOpenAdapter *adapter) {
    auto &power = adapter->runtime;
    NVScopedLock pmGuard(pmTransitionLock);
    NVScopedLock guard(power.lock);
    if (!power.enabled || power.disabled || power.systemTakeover)
        return;
    if (__atomic_load_n(&adapter->nanoTimerFailed, __ATOMIC_ACQUIRE)) {
        guard.unlock();
        NVRM_DBG("GPU %u: disabling RTD3 after nano timer failure", adapter->info.gpuIndex);
        disableRuntime(adapter);
        wakeRuntime(adapter, false);
        return;
    }
    uint64_t now = 0;
    clock_get_uptime(&now);
    if (power.demandRefs ||
        now < power.deadline ||
        (power.state != NVRMRuntimePower::Active && power.state != NVRMRuntimePower::Idle))
        return;
    power.expired = true;
    if (power.passiveRefs)
        return;
    const auto generation = power.generation;
    const bool wasIdle = power.state == NVRMRuntimePower::Idle;
    // A completion can race the idle hook before it reports a veto.
    __atomic_store_n(&power.idleRetryPending, true, __ATOMIC_RELEASE);
    guard.unlock();

    const bool eligible = (wasIdle || !adapter->suspended) && runtimeEligible(adapter);
    const bool rmIdle = eligible && rmRuntimeIdle(adapter);
    bool idle = false;
    if (rmIdle) {
        NVScopedLock hooks(adapter->pmHookLock);
        idle = adapter->runtimeIdleHook && adapter->runtimeIdleHook(adapter->pmHookContext, !wasIdle);
    }
    guard.lock();
    // A reader may have both arrived and departed during the hook. Its put queued the retry.
    if (generation != power.generation || power.demandRefs || power.passiveRefs || power.systemTakeover)
        return;
    power.expired = false;
    if (!idle) {
#ifdef DEBUG
        const char *reason = !eligible ? "ineligible" : !rmIdle ? "RM resources" : "accelerator busy";
        if (power.idleVeto != reason) {
            power.idleVeto = reason;
            NVRM_DBG("GPU %u: RTD3 entry deferred (%s)", adapter->info.gpuIndex, reason);
        }
#endif
        const bool released = power.state == NVRMRuntimePower::Idle;
        if (released)
            clearIdleRetry(power);
        guard.unlock();
        if (released)
            wakeRuntime(adapter, false);
        return;
    }
#ifdef DEBUG
    power.idleVeto = nullptr;
#endif
    if (power.state == NVRMRuntimePower::Active) {
        clearIdleRetry(power);
        power.state = NVRMRuntimePower::Idle;
        power.transitionOwner = current_thread();
        guard.unlock();

        quiesceAdapter(adapter, false);
        stopNvkmsEvents(adapter->nvkmsKapiDevice, false);
        drainNvkmsDevice(adapter);
        pauseRuntimeTimers(true);
        // Unmapping is an external RM call and must precede the last coarse release.
        if (!setReadbackMapped(adapter, false)) {
            NVRM_DBG("GPU %u: RTD3 entry deferred (BAR1 readback)", adapter->info.gpuIndex);
            retryRuntimeOnce(power);
            finishRuntimeWake(adapter, false);
            return;
        }
        NVRM_DBG("GPU %u: Active -> Idle, releasing COARSE", adapter->info.gpuIndex);
        rm_unref_dynamic_power(nullptr, &adapter->nv, NV_DYNAMIC_PM_COARSE);
        guard.lock();
        power.transitionOwner = nullptr;
        return;
    }
    if (power.rmVotes) {
        clearIdleRetry(power);
        return;
    }
    // Keep completions armed through the drain and any rollback to Active.
    power.state = NVRMRuntimePower::Entering;
    power.transitionOwner = current_thread();
    guard.unlock();

    const bool drained =
        os_flush_work_queue(adapter->workQueue, NV_FALSE) == NV_OK && os_flush_work_queue(nullptr, NV_FALSE) == NV_OK;
    const bool resourcesReady = drained && rmRuntimeIdle(adapter) && runtimeEligible(adapter);
    bool ready;
    {
        NVScopedLock mappings(adapter->mmapLock);
        guard.lock();
        ready = resourcesReady &&
                !power.demandRefs &&
                !power.passiveRefs &&
                !power.rmVotes &&
                !power.systemTakeover &&
                adapter->allMappingsRevoked &&
                !adapter->safeToMmap;
        guard.unlock();
    }
    if (!ready) {
        NVRM_DBG("GPU %u: RTD3 entry deferred (%s)",
                 adapter->info.gpuIndex,
                 !drained          ? "work queue"
                 : !resourcesReady ? "RM resources"
                                   : "votes or mappings");
        if (!drained)
            retryRuntimeOnce(power);
        wakeRuntime(adapter, false);
        return;
    }
    NvBool tryAgain = NV_FALSE;
    const auto status = rm_transition_dynamic_power(nullptr, &adapter->nv, NV_TRUE, &tryAgain);
    if ((adapter->nv.flags & NV_FLAG_TRIGGER_FLR) || (status != NV_OK && tryAgain != NV_TRUE)) {
        quarantine(adapter, "RTD3 RM entry failed");
        return;
    }
    if (tryAgain == NV_TRUE) {
        NVRM_DBG("GPU %u: RTD3 entry deferred (RM retry, status 0x%x)", adapter->info.gpuIndex, status);
        retryRuntimeOnce(power);
        wakeRuntime(adapter, false);
        return;
    }
    guard.lock();
    clearIdleRetry(power);
    power.rmRetryUsed = false;
    guard.unlock();
    power.rmEntered = true;
    nv_power_info_t info {};
    rm_get_power_info(nullptr, &adapter->nv, &info);
    power.gcoff =
        info.vidmem_power_status && !strcmp(info.vidmem_power_status, "Off") && !adapter->nv.d0_state_in_suspend;
    if (!power.gcoff) {
        NVRM_LOG("GPU %u: RM did not enter GCOFF, disabling RTD3", adapter->info.gpuIndex);
        disableRuntime(adapter);
        wakeRuntime(adapter, false);
        return;
    }
    disableInterrupts(adapter);
    pauseWorkQueue(adapter->workQueue, true);
    const auto index = adapter->info.gpuIndex;
    auto *pci = adapter->pciDevice;
    bool asleep = false;
    if (os_flush_work_queue(adapter->workQueue, NV_FALSE) != NV_OK || os_flush_work_queue(nullptr, NV_FALSE) != NV_OK) {
        quarantine(adapter, "RTD3 work queue drain failed");
        return;
    }
    guard.lock();
    if (power.systemTakeover || power.demandRefs || power.rmVotes) {
        guard.unlock();
        wakeRuntime(adapter, false);
        return;
    }
    guard.unlock();
    if (!setNvopPowerDown(adapter, true)) {
        NVRM_LOG("GPU %u: RTD3 power-down authorization failed", index);
    } else {
        bool pciSaved = false;
        if (pci->enablePCIPowerManagement(kPCIPMCSPowerStateD3) == kIOReturnSuccess) {
            // The bridge requests Doze even when saving the configuration fails.
            power.pciDozeAttempted = true;
            pciSaved = pci->saveDeviceState(0) == kIOReturnSuccess;
        }
        if (!pciSaved) {
            NVRM_LOG("GPU %u: RTD3 PCI save failed, disabling RTD3", index);
        } else {
            const auto id = pci->configRead32(kIOPCIConfigVendorID);
            asleep = id == UINT32_MAX;
            if ((id & UINT16_MAX) == adapter->info.pciVendorId)
                NVRM_LOG("GPU %u: RTD3 remained in D3hot (id=0x%08x), restoring P8 and disabling RTD3", index, id);
            else if (!asleep)
                NVRM_LOG("GPU %u: unexpected PCI identity after RTD3 (0x%08x), disabling RTD3", index, id);
        }
    }
    if (asleep) {
        guard.lock();
        power.state = NVRMRuntimePower::Asleep;
        power.transitionOwner = nullptr;
        guard.unlock();
        NVRM_DBG("GPU %u: RTD3 GCOFF entered, PCI function unavailable", index);
    } else {
        disableRuntime(adapter);
        wakeRuntime(adapter, false);
    }
}

static void notifyRuntimeDisabled(NVRMOpenAdapter *adapter, NVScopedLock &guard) {
    auto &power = adapter->runtime;
    if (power.enabled && power.disabled) {
        power.enabled = false;
        guard.unlock();
        notifyAdapterEvents(adapter, NVRM_EVENT_MASK_RUNTIME_DISABLED);
        guard.lock();
    }
}

static void runtimeWorker(thread_call_param_t context, thread_call_param_t) {
    auto *adapter = static_cast<NVRMOpenAdapter *>(context);
    tryRuntimeSleep(adapter);
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    notifyRuntimeDisabled(adapter, guard);
    if (!--power.calls)
        IOLockWakeup(power.lock, &power.calls, false);
}

static void initRuntimePower(NVRMOpenAdapter *adapter) {
    const auto policy = runtimePowerPolicy();
    if (policy == NVRMRuntimePowerPolicy::Disabled ||
        adapter->info.arch < (policy == NVRMRuntimePowerPolicy::Fine ? NVRM_ARCH_TURING : NVRM_ARCH_AMPERE) ||
        !isNotebookChassis() ||
        adapter->bootConsole.owned() ||
        (adapter->nv.flags & NV_FLAG_PASSTHRU))
        return;
    const bool pr3Present = runtimeResources(adapter->pciDevice);
    if (!pr3Present)
        return;
    auto &power = adapter->runtime;
    power.timer = thread_call_allocate_with_options(
        runtimeWorker, adapter, THREAD_CALL_PRIORITY_KERNEL, THREAD_CALL_OPTIONS_ONCE);
    if (!power.timer)
        return;
    adapter->runtimeCandidate = true;
    // RM calls nv_allow_runtime_suspend only when its default policy resolves to fine.
    power.allowed = policy == NVRMRuntimePowerPolicy::Fine;
    power.rmVotes = 1;
    rm_init_dynamic_power_management(nullptr, &adapter->nv, pr3Present);
}

static void probeRuntimePower(NVRMOpenAdapter *adapter) {
    if (runtimeEligible(adapter) &&
        rmReadCurrentPstate(adapter) == NV_OK &&
        rm_ref_dynamic_power(nullptr, &adapter->nv, NV_DYNAMIC_PM_COARSE) == NV_OK) {
        adapter->info.runtimePower = 1;
        rm_enable_dynamic_power_management(nullptr, &adapter->nv);
    }
}

static void takeOverRuntime(NVRMOpenAdapter *adapter, bool stopping = false) {
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    power.systemTakeover = true;
    power.stopping |= stopping;
    power.rmRetryUsed = false;
    clearIdleRetry(power);
    if (power.timer && !power.disabled && thread_call_cancel(power.timer))
        --power.calls;
}

static void stopRuntimeWorker(NVRMOpenAdapter *adapter) {
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    while (power.calls || power.joiners)
        IOLockSleep(power.lock, &power.calls, THREAD_UNINT);
}

static IOReturn resumeRm(NVRMOpenAdapter *adapter, NVScopedLock &pmGuard) {
    using Sleep = NVRMOpenAdapter::Sleep;
    const bool failed = adapter->sleep == Sleep::StopFailed || adapter->sleep == Sleep::StandbyFailed;
    if (adapter->sleep == Sleep::Standby || adapter->sleep == Sleep::StandbyFailed) {
        refreshPowerSource();
        const NV_STATUS status = restorePower(adapter);
        if (status != NV_OK) {
            disableInterrupts(adapter);
            NVRM_LOG("RM resume failed (0x%x)", status);
            return kIOReturnIOError;
        }
        // A restart retry must not reprogram PCI decode or resume an already live RM.
        adapter->nv.flags &= ~NV_FLAG_SUSPENDED;
    }
    if (failed && rmReadCurrentPstate(adapter) != NV_OK) {
        quarantine(adapter, "GSP unresponsive after failed suspend");
        return kIOReturnIOError;
    }
    adapter->sleep = Sleep::Restart;
    if (!restartClientChannels(adapter)) {
        disableInterrupts(adapter);
        return kIOReturnIOError;
    }
    if (adapter->nv.rc_timer_enabled && adapter->rcTimer) {
        adapter->rcTimer->setTimeout(1, kSecondScale);
    }
    adapter->sleep = Sleep::Awake;
    {
        NVScopedLock guard(adapter->runtime.lock);
        adapter->runtime.systemTakeover = adapter->runtime.stopping;
        scheduleIdle(adapter->runtime, true);
    }
    {
        NVScopedLock guard(adapter->pmHookLock);
        if (adapter->postResumeHook)
            adapter->postResumeHook(adapter->pmHookContext, adapter->vramPreserved);
    }
    replayPowerEvents(adapter);
    return resumeDisplays(pmGuard, adapter);
}

static bool systemHibernating() {
    constexpr char kIOHibernateStateKey[] = "IOHibernateState";
    constexpr uint32_t kIOHibernateStateHibernating = 1;
    auto *root = IOService::getPMRootDomain();
    auto *property = root ? root->copyProperty(kIOHibernateStateKey) : nullptr;
    auto *data = OSDynamicCast(OSData, property);
    uint32_t state = 0;
    if (data && data->getLength() == sizeof(state))
        memcpy(&state, data->getBytesNoCopy(), sizeof(state));
    OSSafeReleaseNULL(property);
    return state == kIOHibernateStateHibernating;
}

static void suspendAdapter(NVRMOpenAdapter *adapter) {
    takeOverRuntime(adapter);
    NVScopedLock pmGuard(pmTransitionLock);
    if (!adapter->rmAdapterInit ||
        adapter->stopping ||
        adapter->nv.is_shutdown ||
        adapter->sleep != NVRMOpenAdapter::Sleep::Awake ||
        !wakeRuntime(adapter, true))
        return;
    quiesceAdapter(adapter);
    suspendDisplays();
    nv_revoke_gpu_mappings(&adapter->nv);
    const NV_STATUS stop = rm_stop_user_channels(nullptr, &adapter->nv);
    if (stop != NV_OK) {
        NVRM_LOG("RM channel stop failed (0x%x)", stop);
        adapter->vramPreserved = false;
        adapter->sleep = NVRMOpenAdapter::Sleep::StopFailed;
        disableInterrupts(adapter);
        return;
    }
    adapter->hibernating = systemHibernating();
    adapter->vramPreserved = false;
    const auto action = adapter->hibernating ? NV_PM_ACTION_HIBERNATE : NV_PM_ACTION_STANDBY;
    const NV_STATUS status = rm_power_management(nullptr, &adapter->nv, action);
    if (status == NV_OK) {
        adapter->sleep = NVRMOpenAdapter::Sleep::Standby;
        adapter->nv.flags |= NV_FLAG_SUSPENDED;
    } else {
        // RM may have changed power depth. Its resume path checks the actual depth on power-up.
        adapter->sleep = NVRMOpenAdapter::Sleep::StandbyFailed;
        NVRM_LOG("RM suspend failed (0x%x), keeping clients quiesced until power-up", status);
    }
    disableInterrupts(adapter);
}

IOReturn resumeAdapter(NVRMOpenAdapter *adapter, bool providerOn) {
    NVScopedLock pmGuard(pmTransitionLock);
    bool registered = false;
    for (auto *current : gAdapters) {
        if (current == adapter) {
            registered = true;
            break;
        }
    }
    if (!adapter || !registered || !adapter->rmAdapterInit || adapter->stopping || adapter->nv.is_shutdown) {
        return kIOReturnNotReady;
    }
    using Sleep = NVRMOpenAdapter::Sleep;
    NVScopedLock guard(adapter->runtime.lock);
    if (adapter->runtime.state == NVRMRuntimePower::Quarantined)
        return kIOReturnIOError;
    if (adapter->runtime.stopping || (adapter->runtime.systemTakeover && adapter->sleep == Sleep::Awake))
        return kIOReturnNotReady;
    guard.unlock();
    if (adapter->sleep == Sleep::Awake) {
        if (!wakeRuntime(adapter, false))
            return kIOReturnIOError;
        return displayResumeStatus(adapter);
    }
    const bool failed = adapter->sleep == Sleep::StopFailed || adapter->sleep == Sleep::StandbyFailed;
    if (failed && !providerOn)
        return kIOReturnNotReady;
    const bool standby = adapter->sleep == Sleep::Standby;
    if (!restorePci(adapter, standby && !adapter->hibernating, adapter->hibernating || failed))
        return kIOReturnIOError;
    enableInterrupts(adapter);
    return resumeRm(adapter, pmGuard);
}

static void stopDisplayEvents(NVRMOpenAdapter *adapter) {
    if (!adapter || !adapter->displayFlipLock) {
        return;
    }
    {
        NVScopedLock guard(adapter->displayFlipLock);
        adapter->flipEventsEnabled = false;
    }
    if (auto *dev = retainNvkmsDevice(adapter)) {
        if (!adapter->nv.is_shutdown && adapter->nvkmsKapiTable.declareEventInterest) {
            adapter->nvkmsKapiTable.declareEventInterest(dev, 0U);
        }
        stopNvkmsEvents(dev);
        releaseNvkmsDevice(adapter);
    } else if (adapter->nvkmsDeviceLock) {
        const auto state = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
        auto *suspendedDev = adapter->nvkmsKapiDevice;
        IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, state);
        if (suspendedDev) {
            stopNvkmsEvents(suspendedDev);
        }
    }
}

static bool teardownNvkmsDevice(NVRMOpenAdapter *adapter) {
    drainNvkmsDevice(adapter);
    nvkmsResetBacklight(adapter);

    auto *dev = adapter->nvkmsKapiDevice;
    if (adapter->nv.is_shutdown) {
        if (dev) {
            detachSuspendedNvkmsDevice(adapter, dev);
        }
        return true;
    }
    if (!dev)
        return drainScanoutBackings(adapter, nullptr);
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    if (adapter->nvkmsOwnerHeld && kapi.releaseOwnership != nullptr) {
        kapi.releaseOwnership(dev);
        adapter->nvkmsOwnerHeld = false;
    }
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        NVHeadTeardownHandles td {};
        {
            NVScopedLock guard(adapter->displayFlipLock);
            adapter->heads[h].commitDisable(td);
        }
        nvkmsNotifyHeadEvent(adapter, h, NVRM_DISPLAY_EVENT_MODESET, td.sequence);
        nvkmsFreeHeadAuxSurfaces(adapter, h, dev, td);
        td.scanout.release(adapter, dev);
    }

    adapter->firstModesetCommitted = false;
    drainDeferredSurfaces(adapter, dev);
    if (!drainScanoutBackings(adapter, dev)) {
        // Remove EVO from global power walks but leave the RM client backing published descriptors alive.
        __atomic_store_n(&adapter->nv.is_shutdown, NV_TRUE, __ATOMIC_RELEASE);
        detachSuspendedNvkmsDevice(adapter, dev);
        return false;
    }
    {
        const auto state = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
        adapter->nvkmsKapiDevice = nullptr;
        IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, state);
    }
    nvkmsFreeQueryClient(adapter);
    if (kapi.freeDevice != nullptr) {
        kapi.freeDevice(dev);
    }
    return true;
}

static bool shutdownGspRmCore(NVRMOpenAdapter *adapter) {
    if (os_flush_work_queue(nullptr, NV_TRUE) != NV_OK || !rmClientShutdown(adapter))
        return false;
    if (adapter->rcTimer != nullptr) {
        adapter->rcTimer->cancelTimeout();
    }
    if (adapter->rmAdapterInit) {
        // Keep MSI interrupts active during rm_disable_adapter() so GSP-RM unload RPCs drain,
        // then disable interrupts before rm_shutdown_adapter() tears down BAR1/WPR2/GSP.
        __atomic_store_n(&adapter->optimusOwner, current_thread(), __ATOMIC_RELEASE);
        rm_disable_adapter(nullptr, &adapter->nv);
        disableInterrupts(adapter);
        rm_shutdown_adapter(nullptr, &adapter->nv);
        __atomic_store_n(&adapter->optimusOwner, nullptr, __ATOMIC_RELEASE);
        __atomic_store_n(&adapter->rmAdapterInit, false, __ATOMIC_RELEASE);
        adapter->info.gspRmActive = 0;
        adapter->nv.flags &= ~NV_FLAG_INITIALIZED;
    }
    if ((adapter->nv.flags & NV_FLAG_TRIGGER_FLR) != 0U) {
        nv_trigger_gpu_flr(&adapter->nv);
        adapter->nv.flags &= ~NV_FLAG_TRIGGER_FLR;
    }
    return !adapter->flrFailed;
}

}

extern "C" bool nvrm_kpi_runtime_get(NVRMOpenAdapter *adapter, bool wake) {
    using namespace NVRMOpenRegistry;
    RuntimeAdapterPin pin(adapter, false);
    if (!pin)
        return false;
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    if (power.systemTakeover ||
        power.transitionOwner == current_thread() ||
        !__atomic_load_n(&adapter->rmAdapterInit, __ATOMIC_ACQUIRE) ||
        power.state == NVRMRuntimePower::Quarantined ||
        __atomic_load_n(&adapter->nv.is_shutdown, __ATOMIC_ACQUIRE))
        return false;
    if (!wake) {
        if (power.state != NVRMRuntimePower::Active)
            return false;
        ++power.passiveRefs;
        ++power.generation;
        return true;
    }
    if (power.rmRetryUsed) {
        power.rmRetryUsed = false;
        if (!power.disabled && thread_call_cancel(power.timer))
            --power.calls;
    }
    ++power.demandRefs;
    ++power.generation;
    if (power.state == NVRMRuntimePower::Active)
        return true;
    ++power.joiners;
    guard.unlock();
    // The provisional demand prevents another entry between wake joiners.
    NVScopedLock pmGuard(pmTransitionLock);
    guard.lock();
    const bool admitted = !power.systemTakeover;
    guard.unlock();
    const bool awake = admitted && wakeRuntime(adapter, false);
    guard.lock();
    if (!--power.joiners && power.stopping)
        IOLockWakeup(power.lock, &power.calls, false);
    if (awake && !power.systemTakeover)
        return true;
    --power.demandRefs;
    return false;
}

extern "C" void nvrm_kpi_runtime_put(NVRMOpenAdapter *adapter, bool wake) {
    using namespace NVRMOpenRegistry;
    RuntimeAdapterPin pin(adapter, true);
    if (!pin)
        return;
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    auto &refs = wake ? power.demandRefs : power.passiveRefs;
    if (!refs || --refs)
        return;
    if (wake) {
        power.rmRetryUsed = false;
        scheduleIdle(power, true);
    } else if (power.expired || power.idleRetryLatched) {
        scheduleIdle(power, false);
    }
}

extern "C" NVRM_EXPORT void nvrm_kpi_runtime_poke_idle(NVRMOpenAdapter *adapter) {
    using namespace NVRMOpenRegistry;
    // FIFO callbacks in the interrupt filter are deferred by notifyAdapterEvents.
    if (os_is_isr())
        return;
    RuntimeAdapterPin pin(adapter, false);
    if (!pin)
        return;
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    retryIdle(power);
}

extern "C" NVRM_EXPORT bool nvrm_kpi_runtime_is_enabled(NVRMOpenAdapter *adapter) {
    using namespace NVRMOpenRegistry;
    RuntimeAdapterPin pin(adapter, false);
    if (!pin)
        return false;
    auto &power = adapter->runtime;
    NVScopedLock guard(power.lock);
    return power.enabled && !power.disabled && power.state != NVRMRuntimePower::Quarantined;
}

OSDefineMetaClassAndStructors(NVRMOpen, super);

static constexpr uint16_t kNVIDIAPciVendorId = 0x10DE;
static IOPMPowerState kNVRMOpenPowerStates[2] {
    {kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {kIOPMPowerStateVersion1, kIOPMPowerOn | kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0},
};

IOService *NVRMOpen::probe(IOService *provider, SInt32 *score) {
    if (PE_parse_boot_argn("-nvrmoff", nullptr, 0) || !OSDynamicCast(IOPCIDevice, provider)) {
        return nullptr;
    }
    return super::probe(provider, score);
}

IOPCIDevice *NVRMOpenRegistry::copyDisplayAudioFunction(IOPCIDevice *gpu) {
    if (!gpu || gpu->getFunctionNumber() != 0 || !gpu->getProvider())
        return nullptr;
    OSIterator *siblings = gpu->getProvider()->getChildIterator(gIOServicePlane);
    if (!siblings)
        return nullptr;
    IOPCIDevice *result = nullptr;
    while (auto *entry = siblings->getNextObject()) {
        auto *audio = OSDynamicCast(IOPCIDevice, entry);
        if (!audio ||
            audio->getFunctionNumber() != 1 ||
            audio->getBusNumber() != gpu->getBusNumber() ||
            audio->getDeviceNumber() != gpu->getDeviceNumber() ||
            audio->isInactive())
            continue;
        audio->retain();
        result = audio;
        break;
    }
    siblings->release();
    return result;
}

NVRMDisplayAudioPower NVRMOpenRegistry::queryDisplayAudioPower(IOPCIDevice *audio, NvKmsKapiDisplay display) {
    if (!audio || !display || !gRegistryLock)
        return NVRMDisplayAudioPower::On;
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        NVRMOpenAdapter *adapter = gAdapters[i];
        if (!adapter ||
            !adapter->pciDevice ||
            adapter->pciDevice->getProvider() != audio->getProvider() ||
            adapter->pciDevice->getBusNumber() != audio->getBusNumber() ||
            adapter->pciDevice->getDeviceNumber() != audio->getDeviceNumber())
            continue;
        if (!adapter->displayTopologyLock)
            break;
        NVScopedLock topo(adapter->displayTopologyLock);
        for (const auto &hold : adapter->audioHolds) {
            if (hold.display == display && hold.state != NVRMDisplayAudioPower::On)
                return hold.state;
        }
        break;
    }
    return NVRMDisplayAudioPower::On;
}

static void setDisplayAudioMatching(IOPCIDevice *gpu, bool enabled) {
    auto *audio = NVRMOpenRegistry::copyDisplayAudioFunction(gpu);
    if (!audio)
        return;
    if (!enabled) {
        audio->removeProperty("NVDisplayAudio");
        if (auto *client = audio->copyClientWithCategory(gIODefaultMatchCategoryKey)) {
            if (client->metaCast("NVHDADevice"))
                client->terminate(kIOServiceRequired);
            client->release();
        }
    } else if (!audio->isOpen() && audio->setProperty("NVDisplayAudio", kOSBooleanTrue)) {
        audio->registerService();
    }
    audio->release();
}

bool NVRMOpen::start(IOService *provider) {
    if (!super::start(provider)) {
        return false;
    }
    if (startAdapter(provider)) {
        return true;
    }
    if (_pciDevice) {
        teardown();
    }
    super::stop(provider);
    return false;
}

bool NVRMOpen::startAdapter(IOService *provider) {
    auto *pci = OSDynamicCast(IOPCIDevice, provider);
    if (!pci || !NVRMOpenRegistry::initialize()) {
        return false;
    }
    {
        NVScopedLock guard(NVRMOpenRegistry::pmTransitionLock);
        for (auto *failed : NVRMOpenRegistry::gQuarantined) {
            if (failed &&
                failed->info.pciBus == pci->getBusNumber() &&
                failed->info.pciDevice == pci->getDeviceNumber() &&
                failed->info.pciFunction == pci->getFunctionNumber()) {
                return false;
            }
        }
    }
    if (!pci->open(this)) {
        NVRM_LOG("Failed to open IOPCIDevice provider");
        return false;
    }
    _pciDevice = pci;
    _pciDevice->retain();
    _pciDevice->setMemoryEnable(true);
    _pciDevice->setBusMasterEnable(true);
    _pciDevice->enablePCIPowerManagement(kPCIPMCSPowerStateD0);

    _adapter = static_cast<NVRMOpenAdapter *>(IOMallocZero(sizeof(NVRMOpenAdapter)));
    if (_adapter == nullptr) {
        return false;
    }

    _adapter->pciDevice = _pciDevice;
    _adapter->runtime.lock = IOLockAlloc();
    _adapter->pmHookLock = IOLockAlloc();
    _adapter->mmapLock = IOLockAlloc();
    _adapter->bar1MapLock = IOLockAlloc();
    _adapter->displayFlipLock = IOLockAlloc();
    _adapter->displayTopologyLock = IOLockAlloc();
    _adapter->displayI2cLock = IOLockAlloc();
    _adapter->backlightLock = IOLockAlloc();
    _displayStartLock = IOLockAlloc();
    _adapter->clientReleases.lock = IORecursiveLockAlloc();
    _adapter->rmTelemetryLock = IOLockAlloc();
    _adapter->eventLock = IOSimpleLockAlloc();
    _adapter->nvkmsDeviceLock = IOSimpleLockAlloc();
    _adapter->workLoop = IOWorkLoop::workLoop();
    _adapter->workQueue = NVRMOpenRegistry::allocWorkQueue();
    _adapter->safeToMmap = true;
    if (!_adapter->runtime.lock ||
        _adapter->pmHookLock == nullptr ||
        _adapter->mmapLock == nullptr ||
        _adapter->bar1MapLock == nullptr ||
        _adapter->displayFlipLock == nullptr ||
        _adapter->displayTopologyLock == nullptr ||
        _adapter->displayI2cLock == nullptr ||
        _adapter->backlightLock == nullptr ||
        _displayStartLock == nullptr ||
        _adapter->clientReleases.lock == nullptr ||
        _adapter->rmTelemetryLock == nullptr ||
        _adapter->eventLock == nullptr ||
        _adapter->nvkmsDeviceLock == nullptr ||
        _adapter->workLoop == nullptr ||
        _adapter->workQueue == nullptr) {
        return false;
    }

    const uint16_t vendorId = _pciDevice->configRead16(kIOPCIConfigVendorID);
    const uint16_t deviceId = _pciDevice->configRead16(kIOPCIConfigDeviceID);
    const uint16_t subVendorId = _pciDevice->configRead16(kIOPCIConfigSubSystemVendorID);
    const uint16_t subDeviceId = _pciDevice->configRead16(kIOPCIConfigSubSystemID);
    const uint8_t subClass = _pciDevice->configRead8(kIOPCIConfigClassCode + 1);
    const uint8_t bus = _pciDevice->getBusNumber();
    const uint8_t dev = _pciDevice->getDeviceNumber();
    const uint8_t fn = _pciDevice->getFunctionNumber();

    _adapter->pciSubClass = subClass;
    _adapter->dmaDev.adapter = _adapter;
    _adapter->dmaDev.addressBits = 47;
    _adapter->info.kpiVersion = NVRM_OPEN_KPI_VERSION;
    _adapter->displayOnly = PE_parse_boot_argn("-nvnomtl", nullptr, 0) || _pciDevice->getProperty("disable-metal");
    _adapter->info.pciVendorId = vendorId;
    _adapter->info.pciDeviceId = deviceId;
    _adapter->info.pciSubVendorId = subVendorId;
    _adapter->info.pciSubDeviceId = subDeviceId;
    _adapter->info.pciDomain = 0;
    _adapter->info.pciBus = bus;
    _adapter->info.pciDevice = dev;
    _adapter->info.pciFunction = fn;
    _adapter->info.gpuId =
        (static_cast<uint32_t>(bus) << 8) | (static_cast<uint32_t>(dev) << 3) | static_cast<uint32_t>(fn);

    nv_state_t *nv = &_adapter->nv;
    nv->os_state = _adapter;
    nv->dma_dev = &_adapter->dmaDev;
    nv->handle = _pciDevice;
    nv->gpu_id = _adapter->info.gpuId;
    nv->pci_info.domain = 0;
    nv->pci_info.bus = bus;
    nv->pci_info.slot = dev;
    nv->pci_info.function = fn;
    nv->pci_info.vendor_id = vendorId;
    nv->pci_info.device_id = deviceId;
    nv->subsystem_vendor = subVendorId;
    nv->subsystem_id = subDeviceId;
    nv->dma_mask = 0x00007FFFFFFFFFFFULL;
    nv->queue = _adapter->workQueue;
    nv->cpu_numa_node_id = -1;
    nv->request_firmware = NV_TRUE;
    nv->request_fw_client_rm = NV_TRUE;
    nv->allow_fallback_to_monolithic_rm = NV_FALSE;

    // RM resolves its PCI handle through the registry before the first BAR0 read.
    if (!NVRMOpenRegistry::registerAdapter(_adapter)) {
        NVRM_LOG("Failed to register adapter in NVRMOpenRegistry");
        return false;
    }

    // The firewall check can enter the GPU manager even for the first adapter.
    if (!NVRMOpenRegistry::retainGlobalRm()) {
        NVRM_LOG("rm_init_rm() failed");
        return false;
    }
    _rmGlobalRef = true;
    if (vendorId != kNVIDIAPciVendorId ||
        deviceId == UINT16_MAX ||
        !rm_wait_for_bar_firewall(nullptr, nv->pci_info.domain, bus, dev, fn, deviceId, subDeviceId)) {
        NVRM_LOG("PCI device unavailable or BAR firewall timeout");
        return false;
    }

    uint32_t pmcBoot0 = 0;
    uint32_t pmcBoot42 = 0;
    if (!probePciBars(&pmcBoot0, &pmcBoot42)) {
        NVRM_LOG("Failed to probe PCI BARs");
        return false;
    }

    if (!NVRMOpenRegistry::identifyGpu(pmcBoot0, pmcBoot42, _adapter->info)) {
        NVRM_LOG("Skipping unsupported non-GSP GPU PCI 10DE:%04X (PMC_BOOT_0=0x%08X, PMC_BOOT_42=0x%08X)",
                 deviceId,
                 pmcBoot0,
                 pmcBoot42);
        return false;
    }

    bool consoleMoved = false;
    if (!prepareBar1(consoleMoved)) {
        return false;
    }
    const auto console = NVRMOpenRegistry::classifyBootConsole(_adapter);
    {
        NVScopedLock guard(NVRMOpenRegistry::gRegistryLock);
        _adapter->bootConsole = console;
    }

    if (!setupInterrupts()) {
        NVRM_LOG("Failed to configure PCIe MSI/MSI-X interrupts");
        return false;
    }

    {
        NVScopedLock guard(NVRMOpenRegistry::pmTransitionLock);
        NVRMOpenRegistry::refreshPowerSource();
    }
    if (!bringupGspRm()) {
        NVRM_LOG("GSP-RM initialization failed for %s", _adapter->info.chipName);
        return false;
    }

    if (!_adapter->rmUsermodeMap) {
        _adapter->displayOnly = true;
    }
    if (_adapter->displayOnly) {
        NVRM_DBG("Disabling GPU acceleration for %s at PCI %02x:%02x.%x", _adapter->info.chipName, bus, dev, fn);
    }

    setupPowerSourceMonitoring();

    PMinit();
    provider->joinPMtree(this);
    registerPowerDriver(this, kNVRMOpenPowerStates, 2);
    _pmInitialized = true;

    const bool displayReady = bringupNvkmsAndDisplay();
    if (consoleMoved && (!displayReady || !_fbCount || _adapter->info.displayCapability != NVRM_DISPLAY_CAPABLE)) {
        NVRM_LOG("Display startup failed after moving the firmware console");
        return false;
    }
    if (!displayReady) {
        NVRM_LOG("NVKMS display initialization failed, continuing without modesetting");
    }

    publishGpuRegistryProperties();
    if (displayReady && _fbCount && _adapter->info.displayCapability == NVRM_DISPLAY_CAPABLE)
        setDisplayAudioMatching(_pciDevice, true);

    if (_adapter->info.runtimePower) {
        NVScopedLock guard(_adapter->runtime.lock);
        _adapter->runtime.enabled = true;
    }

    if (!_adapter->displayOnly) {
        matchAccelerator();
    }

    if (_adapter->info.runtimePower) {
        NVScopedLock guard(_adapter->runtime.lock);
        NVRMOpenRegistry::scheduleIdle(_adapter->runtime, true);
    }
    registerService();
    NVRM_DBG("Started %s at PCI %02x:%02x.%x (BAR1=%llu MiB, GSP-RM=%u)",
             _adapter->info.chipName,
             bus,
             dev,
             fn,
             _adapter->info.bar1Length >> kBar1MiBShift,
             _adapter->info.gspRmActive);
    return true;
}

void NVRMOpen::matchAccelerator() {
    // With registered framebuffers IOAccelerator needs a VRAM descriptor to reenable clients after a mode change.
    NVScopedLock guard(_displayStartLock);
    bool canMatch = _fbCount == 0;
    for (uint32_t i = 0; i < _fbCount && !canMatch; ++i) {
        canMatch = _framebuffers[i]->hasAcceleratorBacking();
    }
    guard.unlock();
    if (canMatch) {
        NVRMOpenRegistry::rmSetUploadBudget(_adapter);
        if (_pciDevice->setProperty("LoadAccelerator", kOSBooleanTrue)) {
            _pciDevice->registerService();
            return;
        }
        NVRM_LOG("Failed to publish LoadAccelerator");
    } else {
        NVRM_LOG("No framebuffer VRAM descriptor available, withholding accelerator matching");
    }
    disableAcceleration(_pciDevice);
}

IOReturn NVRMOpen::disableAcceleration(IOService *provider) {
    NVDADisplayFramebuffer *heads[NVKMS_KAPI_MAX_HEADS] {};
    {
        NVScopedLock pmGuard(NVRMOpenRegistry::pmTransitionLock);
        if (provider != _pciDevice ||
            !_adapter ||
            _adapter->stopping ||
            _adapter->nv.is_shutdown ||
            !_adapter->displayTopologyLock)
            return kIOReturnNotReady;
        _pciDevice->removeProperty("LoadAccelerator");
        NVScopedLock topologyGuard(_adapter->displayTopologyLock);
        if (__atomic_load_n(&_adapter->displayOnly, __ATOMIC_ACQUIRE))
            return kIOReturnSuccess;
        __atomic_store_n(&_adapter->displayOnly, true, __ATOMIC_RELEASE);
        // Pipe matching sees a head before start succeeds. Only retain completed starts for recovery.
        for (uint32_t i = 0; i < _fbCount; ++i) {
            heads[i] = _framebuffers[i];
            heads[i]->retain();
        }
    }
    // The graphics controller gate can reenter PM during a modeset.
    for (auto *fb : heads) {
        if (fb) {
            fb->disableAcceleration();
            fb->release();
        }
    }
    return kIOReturnSuccess;
}

IOReturn NVRMOpen::message(UInt32 type, IOService *provider, void *argument) {
    if (type == NVRM_MSG_ACCELERATOR_START_FAILED)
        return disableAcceleration(provider);
    return super::message(type, provider, argument);
}

void NVRMOpen::teardown() {
    if (_adapter)
        NVRMOpenRegistry::takeOverRuntime(_adapter, true);
    if (_pmInitialized) {
        PMstop();
        _pmInitialized = false;
    }
    if (_pciDevice != nullptr) {
        _pciDevice->removeProperty("LoadAccelerator");
        _pciDevice->removeProperty("NVRuntimePower");
        setDisplayAudioMatching(_pciDevice, false);
    }

    teardownPowerSourceMonitoring();
    NVScopedLock pmGuard(NVRMOpenRegistry::pmTransitionLock);
    stopAdapter(pmGuard);
    if (_nvkmsRef) {
        NVRMOpenRegistry::resumeDisplays(pmGuard);
        pmGuard.lock();
        NVRMOpenRegistry::releaseGlobalNvkms();
        _nvkmsRef = false;
    }
    if (_adapter) {
        // Even failed bring-up can leave an interrupt filter and queued work referencing RM state.
        teardownInterrupts();
        NVRMOpenRegistry::closeWorkQueue(_adapter->workQueue);
    }
    bool hookAttached = false;
    if (_adapter && _adapter->pmHookLock) {
        NVScopedLock hookGuard(_adapter->pmHookLock);
        hookAttached = _adapter->pmHookContext != nullptr;
    }
    if (_adapter && (_adapter->rmAdapterInit || _adapter->flrFailed || hookAttached)) {
        // Retain the backing until RM destruction, requested reset, and sibling detachment are confirmed.
        NVRMOpenRegistry::gQuarantined[_adapter->info.gpuIndex] = _adapter;
        NVRMOpenRegistry::unregisterAdapter(_adapter, pmGuard);
        retain();
        pmGuard.unlock();
        if (!_adapter->flrFailed)
            _pciDevice->setBusMasterEnable(false);
        _pciDevice->close(this);
        NVRM_LOG("GPU teardown unconfirmed, reboot required to reclaim it");
        return;
    }
    const bool handedOff = _adapter && __atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE);
    teardownGspRm();

    if (_adapter != nullptr) {
        NVRMOpenRegistry::unregisterAdapter(_adapter, pmGuard);
    }

    clearPciBars();

    if (_adapter != nullptr) {
        if (_adapter->displayFlipScratch != nullptr) {
            IOFree(_adapter->displayFlipScratch, sizeof(NVRMDisplayFlipScratch));
            _adapter->displayFlipScratch = nullptr;
        }
        if (_adapter->nvkmsResInfo != nullptr) {
            IOFree(_adapter->nvkmsResInfo, sizeof(struct NvKmsKapiDeviceResourcesInfo));
            _adapter->nvkmsResInfo = nullptr;
        }
        OSSafeReleaseNULL(_adapter->workLoop);
        if (_adapter->nvkmsDeviceLock != nullptr) {
            IOSimpleLockFree(_adapter->nvkmsDeviceLock);
            _adapter->nvkmsDeviceLock = nullptr;
        }
        if (_adapter->eventLock != nullptr) {
            IOSimpleLockFree(_adapter->eventLock);
            _adapter->eventLock = nullptr;
        }
        if (_adapter->clientReleases.lock) {
            IORecursiveLockFree(_adapter->clientReleases.lock);
            _adapter->clientReleases.lock = nullptr;
        }
        if (_adapter->rmTelemetryLock != nullptr) {
            IOLockFree(_adapter->rmTelemetryLock);
            _adapter->rmTelemetryLock = nullptr;
        }
        if (_displayStartLock) {
            IOLockFree(_displayStartLock);
            _displayStartLock = nullptr;
        }
        if (_adapter->backlightLock) {
            IOLockFree(_adapter->backlightLock);
            _adapter->backlightLock = nullptr;
        }
        if (_adapter->displayI2cLock) {
            IOLockFree(_adapter->displayI2cLock);
            _adapter->displayI2cLock = nullptr;
        }
        if (_adapter->displayTopologyLock != nullptr) {
            IOLockFree(_adapter->displayTopologyLock);
            _adapter->displayTopologyLock = nullptr;
        }
        if (_adapter->bar1MapLock) {
            IOLockFree(_adapter->bar1MapLock);
            _adapter->bar1MapLock = nullptr;
        }
        if (_adapter->displayFlipLock != nullptr) {
            IOLockFree(_adapter->displayFlipLock);
            _adapter->displayFlipLock = nullptr;
        }
        if (_adapter->mmapLock != nullptr) {
            IOLockFree(_adapter->mmapLock);
            _adapter->mmapLock = nullptr;
        }
        if (_adapter->pmHookLock != nullptr) {
            IOLockFree(_adapter->pmHookLock);
            _adapter->pmHookLock = nullptr;
        }
        if (_adapter->runtime.lock)
            IOLockFree(_adapter->runtime.lock);
        IOFree(_adapter, sizeof(NVRMOpenAdapter));
        _adapter = nullptr;
    }

    pmGuard.unlock();
    if (_pciDevice != nullptr) {
        if (_bar1Resized) {
            bar1RestoreFirmware(_pciDevice, false, handedOff);
            _bar1Resized = false;
        }
        if (_pciDevice->isOpen(this)) {
            _pciDevice->close(this);
        }
        OSSafeReleaseNULL(_pciDevice);
    }
}

void NVRMOpen::stop(IOService *provider) {
    teardown();
    super::stop(provider);
}

void NVRMOpen::free() { super::free(); }

IOReturn NVRMOpen::setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) {
    (void)whatDevice;
    if (_adapter) {
        if (powerStateOrdinal == 0) {
            NVRMOpenRegistry::suspendAdapter(_adapter);
        } else if (NVRMOpenRegistry::resumeAdapter(_adapter, true) == kIOReturnSuccess &&
                   !__atomic_load_n(&_adapter->numHeads, __ATOMIC_ACQUIRE) &&
                   __atomic_load_n(&_adapter->numHwHeads, __ATOMIC_ACQUIRE)) {
            NVNvkmsDeviceRef dev(_adapter);
            if (dev.get()) {
                startDisplayClients(false);
            }
        }
    }
    return kIOPMAckImplied;
}

bool NVRMOpen::stopAdapter(NVScopedLock &pmGuard) {
    while (_adapter && _adapter->stopping) {
        IOLockSleep(NVRMOpenRegistry::pmTransitionLock, this, THREAD_UNINT);
    }
    if (!_adapter || (_adapter->nv.is_shutdown && !_adapter->nvkmsKapiDevice)) {
        return false;
    }
    {
        NVScopedLock registry(NVRMOpenRegistry::gRegistryLock);
        _adapter->stopping = true;
    }
    NVRMOpenRegistry::takeOverRuntime(_adapter, true);
    // A runtime wake leaves suspension set until ownership has passed directly to teardown.
    const bool awake = NVRMOpenRegistry::wakeRuntime(_adapter, true);
    if (!awake || _adapter->sleep != NVRMOpenAdapter::Sleep::Awake || _adapter->nv.is_shutdown) {
        __atomic_store_n(&_adapter->nv.is_shutdown, NV_TRUE, __ATOMIC_RELEASE);
    } else if (_adapter->rmAdapterInit) {
        NVRMOpenRegistry::quiesceAdapter(_adapter);
    }

    // IOFramebuffer stop takes the controller gate. Its wake callback takes the PM lock.
    pmGuard.unlock();
    NVRMOpenRegistry::stopRuntimeWorker(_adapter);
    stopDisplayClients();
    pmGuard.lock();

    if (!NVRMOpenRegistry::teardownNvkmsDevice(_adapter)) {
        __atomic_store_n(&_adapter->nv.is_shutdown, NV_TRUE, __ATOMIC_RELEASE);
        NVRMOpenRegistry::disableInterrupts(_adapter);
        NVRM_LOG("Display mappings still retained at stop, preserving GPU backing until reboot");
    } else if (!_adapter->nv.is_shutdown) {
        NVScopedLock guard(_adapter->runtime.lock);
        const bool pinned = _adapter->runtime.demandRefs || _adapter->runtime.passiveRefs;
        guard.unlock();
        if (pinned)
            NVRMOpenRegistry::quarantine(_adapter, "runtime references retained at stop");
        else if (!NVRMOpenRegistry::shutdownGspRmCore(_adapter))
            NVRMOpenRegistry::quarantine(_adapter,
                                         _adapter->flrFailed ? "PCIe FLR failed" : "RM client shutdown unconfirmed");
        __atomic_store_n(&_adapter->nv.is_shutdown, NV_TRUE, __ATOMIC_RELEASE);
    }
    // A failed shutdown can disable RTD3 after the last worker has drained.
    if (_adapter->runtime.disabled && _adapter->runtime.enabled) {
        pmGuard.unlock();
        NVScopedLock guard(_adapter->runtime.lock);
        NVRMOpenRegistry::notifyRuntimeDisabled(_adapter, guard);
        guard.unlock();
        pmGuard.lock();
    }
    {
        NVScopedLock registry(NVRMOpenRegistry::gRegistryLock);
        _adapter->stopping = false;
    }
    IOLockWakeup(NVRMOpenRegistry::pmTransitionLock, this, false);
    return true;
}

void NVRMOpen::systemWillShutdown(IOOptionBits specifier) {
    if (specifier == kIOMessageSystemWillRestart || specifier == kIOMessageSystemWillPowerOff) {
        if (_adapter)
            NVRMOpenRegistry::takeOverRuntime(_adapter, true);
        NVScopedLock pmGuard(NVRMOpenRegistry::pmTransitionLock);
        if (stopAdapter(pmGuard) && !_adapter->flrFailed) {
            _pciDevice->setBusMasterEnable(false);
            IODelay(1);
            // A quarantined RM still owns the relocated window behind published descriptors.
            if (!_adapter->rmAdapterInit) {
                bar1RestoreFirmware(_pciDevice, true, true);
                _bar1Resized = false;
            }
        }
    }
    super::systemWillShutdown(specifier);
}

namespace NVRMOpenRegistry {

static uint32_t roundedLimit(int64_t value, uint32_t lower, uint32_t upper) {
    const int64_t rounded = ((value + 250) / 500) * 500;
    return static_cast<uint32_t>(NV_MIN(NV_MAX(rounded, lower), upper));
}

static bool readPpabMsr(NVRMPpab &ppab, uint32_t msr, uint32_t &value) {
    uint32_t hi;
    if (!rdmsr_carefully(msr, &value, &hi))
        return true;
    if (!ppab.msrFaultLogged) {
        NVRM_LOG("NVPCF CPU energy MSR 0x%x unavailable, using baseline", msr);
        ppab.msrFaultLogged = true;
    }
    return false;
}

static bool seedPpab(NVRMPpab &ppab, const NVRMNvpcfState &state, const NVRMPowerPolicyLimits &limits) {
    if (!state.bIsBoostController ||
        !state.bEnableForAC ||
        state.targetTppOffsetmW <= 0 ||
        (!state.incRatio && !state.decRatio) ||
        state.minOutputOffsetmW > state.maxOutputOffsetmW)
        return false;

    const int64_t baseline = ppab.baseline;
    ppab.targetTPP = baseline + state.targetTppOffsetmW;
    // acCeilingmW caps sustained cTGP, while PPAB transfers CPU headroom up to maxmW.
    const int64_t lower = NV_MAX(int64_t(limits.minmW), baseline + state.minOutputOffsetmW);
    const int64_t upper = NV_MIN(NV_MIN(ppab.targetTPP, int64_t(limits.maxmW)), baseline + state.maxOutputOffsetmW);
    if (lower > upper)
        return false;
    ppab.lowerBound = uint32_t(lower);
    ppab.upperBound = uint32_t(upper);

    if (state.filterType == CONTROLLER_FILTER_TYPE_MOVING_MAX) {
        constexpr unsigned capacity = sizeof(ppab.samples) / sizeof(ppab.samples[0]);
        if (!state.filterParam.windowSize || state.filterParam.windowSize > capacity)
            return false;
    } else if (state.filterType != CONTROLLER_FILTER_TYPE_EMWA)
        return false;

    constexpr uint32_t amdPowerUnit = 0xc0010299U;
    constexpr uint32_t amdPackageEnergy = 0xc001029bU;
    uint32_t unitMsr;
    switch (state.cpuType) {
    case NVPCF_SYSDEV_STATIC_TABLE_COMMON_2X_PARAM0_CPU_TYPE_AMD:
        unitMsr = amdPowerUnit;
        ppab.energyMsr = amdPackageEnergy;
        break;
    case NVPCF_SYSDEV_STATIC_TABLE_COMMON_2X_PARAM0_CPU_TYPE_INTEL:
        unitMsr = MSR_IA32_PKG_POWER_SKU_UNIT;
        ppab.energyMsr = MSR_IA32_PKG_ENERGY_STATUS;
        break;
    default:
        return false;
    }
    uint32_t unit;
    if (!readPpabMsr(ppab, unitMsr, unit))
        return false;
    ppab.energyShift = (unit >> 8) & 0x1fU;
    if (!ppab.energyShift || ppab.energyShift > 24 || !readPpabMsr(ppab, ppab.energyMsr, ppab.prevEnergy))
        return false;
    ppab.prevTimeNs = os_get_monotonic_time_ns();

    const uint32_t period = uint32_t(state.samplingPeriodmS) * NV_MAX(state.samplingMulti, 1U);
    // Limit package energy sampling to five wakeups per second.
    ppab.periodMs = NV_MIN(NV_MAX(period, 200U), 1000U);
    return true;
}

static uint32_t filterCpuPower(NVRMPpab &ppab, const NVRMNvpcfState &state, uint32_t sample) {
    if (state.filterType == CONTROLLER_FILTER_TYPE_EMWA) {
        const uint32_t weight = state.filterParam.weight;
        if (ppab.seeded && weight > 0)
            sample = (ppab.filtered * weight + sample * (256U - weight)) >> 8;
        ppab.filtered = sample;
        ppab.seeded = true;
    } else if (state.filterType == CONTROLLER_FILTER_TYPE_MOVING_MAX) {
        const unsigned window = state.filterParam.windowSize;
        ppab.samples[ppab.nextSample] = sample;
        ppab.nextSample = (ppab.nextSample + 1) % window;
        for (unsigned i = 0; i < window; ++i)
            if (ppab.samples[i] > sample)
                sample = ppab.samples[i];
    }
    return sample;
}

enum class CpuSample { Valid, Retry, Fault };

static CpuSample sampleCpuPower(NVRMPpab &ppab, uint32_t &sample) {
    uint32_t energy;
    if (!readPpabMsr(ppab, ppab.energyMsr, energy))
        return CpuSample::Fault;
    const uint64_t now = os_get_monotonic_time_ns();
    const uint64_t dtUs = (now - ppab.prevTimeNs) / 1000ULL;
    if (dtUs < 50000)
        return CpuSample::Retry;
    const uint32_t deltaEnergy = energy - ppab.prevEnergy;
    ppab.prevEnergy = energy;
    ppab.prevTimeNs = now;
    if (dtUs > 10000000)
        return CpuSample::Retry;
    static_assert(UINT32_MAX <= UINT64_MAX / 1000000000ULL);
    const uint64_t energyMicroJ = (uint64_t(deltaEnergy) * 1000000ULL) >> ppab.energyShift;
    const uint64_t milliWatts = (energyMicroJ * 1000ULL) / dtUs;
    sample = static_cast<uint32_t>(NV_MIN(milliWatts, 500000ULL));
    return CpuSample::Valid;
}

static uint32_t ppabTarget(const NVRMPlatformPower &power, uint32_t cpuPower) {
    const auto &ppab = power.ppab;
    const int64_t error = ppab.targetTPP - (int64_t(power.lastApplied) + cpuPower);
    const auto ratio = error >= 0 ? power.nvpcf.incRatio : power.nvpcf.decRatio;
    const uint64_t product = uint64_t(error >= 0 ? error : -error) * ratio;
    const int64_t delta = int64_t((product >> 12) + ((product >> 11) & 1ULL));
    return roundedLimit(int64_t(power.lastApplied) + (error >= 0 ? delta : -delta), ppab.lowerBound, ppab.upperBound);
}

static void schedulePpabLocked(NVRMPlatformPower *power) {
    if (power->stopping || power->paused)
        return;
    uint64_t deadline;
    clock_interval_to_deadline(power->ppab.periodMs, kMillisecondScale, &deadline);
    if (!thread_call_enter_delayed(power->ppabCall, deadline))
        ++power->ppabPending;
}

static bool updatePpab(NVRMOpenAdapter *adapter) {
    auto *power = adapter->platformPower;
    bool ac;
    if (!queryPowerSource(&ac, nullptr) || !ac) {
        restorePowerLimit(adapter);
        power->delivered = 0;
        return false;
    }
    auto &ppab = power->ppab;
    uint32_t sample;
    const auto result = sampleCpuPower(ppab, sample);
    if (result == CpuSample::Retry)
        return true;
    const bool valid = result == CpuSample::Valid;
    const auto target = valid ? ppabTarget(*power, filterCpuPower(ppab, power->nvpcf, sample)) : ppab.baseline;
    const int64_t change = int64_t(target) - power->lastApplied;
    const bool endpoint = target != power->lastApplied &&
                          (target == ppab.upperBound || target == ppab.lowerBound || target == ppab.baseline);
    const bool write = !valid || !power->appliedOnce || endpoint || change >= 1000 || change <= -1000;
    if (write && !applyPowerLimit(adapter, target)) {
        restorePowerLimit(adapter);
        return false;
    }
    return valid;
}

static void ppabWorker(thread_call_param_t context, thread_call_param_t) {
    auto *adapter = static_cast<NVRMOpenAdapter *>(context);
    auto *power = adapter->platformPower;
    // A transition can be draining this callback while holding pmTransitionLock.
    const bool pmLocked = IOLockTryLock(pmTransitionLock);
    NVScopedLock guard(power->lock);
    if (!pmLocked) {
        schedulePpabLocked(power);
    } else if (!power->stopping &&
               !power->paused &&
               !adapter->stopping &&
               !adapter->suspended &&
               adapter->runtime.state == NVRMRuntimePower::Active &&
               !adapter->nv.is_shutdown &&
               adapter->rmClientReady) {
        guard.unlock();
        const bool reschedule = updatePpab(adapter);
        guard.lock();
        if (reschedule)
            schedulePpabLocked(power);
    }
    if (!--power->ppabPending)
        IOLockWakeup(power->lock, &power->ppabPending, false);
    guard.unlock();
    if (pmLocked)
        IOLockUnlock(pmTransitionLock);
}

static void reconcileNvpcf(NVRMOpenAdapter *adapter) {
    auto *power = adapter->platformPower;
    const bool ac = (power->delivered & SourceAC) &&
                    power->busInterest &&
                    !power->bus->isInactive() &&
                    power->published &&
                    !power->sourceWatchFailed &&
                    !gDisableNvpcf;
    if (!ac) {
        restorePowerLimit(adapter);
        if (!gDebugLogging)
            return;
    }
    auto &state = power->nvpcf;
    auto status = rmQueryNvpcfState(adapter, state);
    auto &limits = adapter->powerLimits;
    if ((ac && status == NV_OK) || gDebugLogging) {
        const auto policyStatus = limits.valid ? NV_OK : rmQueryPowerPolicyLimits(adapter, limits);
        if (policyStatus != NV_OK) {
            NVRM_DBG("GPU %u GSP power policy status=0x%x", adapter->info.gpuIndex, policyStatus);
        } else
            NVRM_DBG("GPU %u GSP power policy status=0x%x mainIdx=%u min=%u def=%u max=%u acCeiling=%u (mW)",
                     adapter->info.gpuIndex,
                     policyStatus,
                     limits.mainPolicyIndex,
                     limits.minmW,
                     limits.defaultmW,
                     limits.maxmW,
                     limits.acCeilingmW);
        if (status == NV_OK)
            status = policyStatus;
    }
    if (!ac)
        return;
    if (status != NV_OK) {
        if (power->appliedOnce || status != NV_ERR_NOT_SUPPORTED)
            NVRM_LOG("GPU %u NVPCF policy unavailable (0x%x)", adapter->info.gpuIndex, status);
        restorePowerLimit(adapter);
        return;
    }

    auto &ppab = power->ppab;
    const bool faultLogged = ppab.msrFaultLogged;
    ppab = NVRMPpab {};
    ppab.msrFaultLogged = faultLogged;
    const auto ceiling = limits.acCeilingmW ? NV_MIN(limits.acCeilingmW, limits.maxmW) : limits.maxmW;
    ppab.baseline = roundedLimit(int64_t(limits.defaultmW) + state.ctgpOffsetmW, limits.minmW, ceiling);
    if (!applyPowerLimit(adapter, ppab.baseline)) {
        restorePowerLimit(adapter);
        return;
    }
    const bool boost = power->ppabCall && seedPpab(ppab, state, limits);
    NVRM_DBG("GPU %u NVPCF baseline %u mW, PPAB interval %u ms", adapter->info.gpuIndex, ppab.baseline, ppab.periodMs);
    if (boost) {
        NVScopedLock guard(power->lock);
        power->paused = false;
        schedulePpabLocked(power);
    }
}

}

static void platformPowerWorker(thread_call_param_t context, thread_call_param_t) {
    using namespace NVRMOpenRegistry;
    auto *adapter = static_cast<NVRMOpenAdapter *>(context);
    NVScopedLock pmGuard(pmTransitionLock);
    auto *power = adapter->platformPower;
    NVScopedLock guard(power->lock);
    if (!power->stopping && !adapter->stopping && !adapter->nv.is_shutdown && adapter->rmClientReady) {
        const bool deliver = !adapter->suspended && adapter->runtime.state == NVRMRuntimePower::Active;
        const bool globalReady = deliver && !anyAdapterSuspended();
        const bool refresh = power->sourceDirty;
        const bool status = globalReady && power->statusDirty;
        const auto auxiliary = deliver ? power->auxiliary : 0;
        bool profile = globalReady && power->platformDirty;
        if (profile)
            power->platformDirty = false;
        power->sourceDirty = false;
        if (status)
            power->statusDirty = false;
        if (auxiliary)
            power->auxiliary = 0;
        guard.unlock();

        if (refresh || profile) {
            const bool watchFailed = power->sourceWatchFailed;
            power->sourceWatchFailed = false;
            const auto bits = refreshPowerSource(power);
            profile = power->bus && (profile || bits != power->delivered || watchFailed != power->sourceWatchFailed);
            const bool onAC = (bits & (SourceValid | SourceAC)) == (SourceValid | SourceAC);
            if (profile)
                pausePpab(power);
            if (deliver && !onAC)
                restorePowerLimit(adapter);
            if (!deliver || !(bits & SourceValid)) {
                power->delivered = 0;
            } else if (adapter->mobileConfig && bits != power->delivered) {
                const auto rc = rmSyncPowerSource(adapter, bits & SourceAC);
                power->delivered = rc == NV_OK ? bits : 0;
                NVRM_DBG("GPU %u power source %s, RM status 0x%x",
                         adapter->info.gpuIndex,
                         bits & SourceAC ? "AC" : "battery",
                         rc);
                if (rc == NV_OK) {
                    NVNvkmsDeviceRef dev(adapter);
                    if (dev.get())
                        finishNvkmsPreflight(dev.get());
                } else if (rc != NV_ERR_NOT_SUPPORTED) {
                    NVRM_LOG("GPU %u power source reconciliation failed (0x%x)", adapter->info.gpuIndex, rc);
                }
            }
            if (profile && globalReady)
                reconcileNvpcf(adapter);
            else if (profile) {
                guard.lock();
                power->platformDirty = true;
                guard.unlock();
            }
        }
        if (auxiliary || status)
            NVRM_DBG("GPU %u ACPI auxiliary=0x%x PRH change=%u", adapter->info.gpuIndex, auxiliary, status);
        if (auxiliary)
            rm_acpi_notify(nullptr, &adapter->nv, auxiliary);
        if (status)
            rm_acpi_notify(nullptr, &adapter->nv, PFM_REQ_HNDLR_EVENT_STATUS_CHANGE);
        guard.lock();
    }
    if (!--power->pending)
        IOLockWakeup(power->lock, power, false);
}

void NVRMOpen::setupPowerSourceMonitoring() {
    using namespace NVRMOpenRegistry;
    auto *power = static_cast<NVRMPlatformPower *>(IOMallocZero(sizeof(NVRMPlatformPower)));
    if (!power ||
        !(power->lock = IOLockAlloc()) ||
        !(power->call = thread_call_allocate_with_options(
              platformPowerWorker, _adapter, THREAD_CALL_PRIORITY_KERNEL, THREAD_CALL_OPTIONS_ONCE))) {
        if (power) {
            if (power->lock)
                IOLockFree(power->lock);
            IOFree(power, sizeof(*power));
        }
        NVRM_LOG("Cannot allocate power notification worker");
        return;
    }
    NVScopedLock pmGuard(pmTransitionLock);
    if (auto *matching = IOService::serviceMatching("IOPMPowerSource")) {
        power->published = IOService::addMatchingNotification(
            gIOPublishNotification, matching, powerSourcePublished, power, nullptr, 0);
        matching->release();
    }
    if (!power->published)
        NVRM_LOG("Cannot monitor power source publication");
    const bool notebook = _adapter->mobileConfig && isNotebookChassis();
    if (notebook) {
        power->gpu = findPciAcpiDevice(_pciDevice);
        if (power->gpu) {
            power->gpuInterest = power->gpu->registerInterest(gIOGeneralInterest, acpiPowerInterest, power, nullptr);
            if (power->gpuInterest)
                rm_request_dnotifier_state(nullptr, &_adapter->nv);
            else
                NVRM_LOG("Cannot monitor GPU power notifications");
        }
    }
    if (_adapter->info.gpuIndex == 0 && (!gDisableNvpcf || gDebugLogging) && notebook) {
        power->bus = findNpcfDevice();
        if (!power->bus) {
            NVRM_DBG("NVPCF: no active NPCF device");
        } else if (power->bus->validateObject("_DSM") != kIOReturnSuccess) {
            NVRM_DBG("NVPCF: NPCF device lacks _DSM");
            OSSafeReleaseNULL(power->bus);
        } else {
            power->busInterest = power->bus->registerInterest(gIOGeneralInterest, acpiPowerInterest, power, nullptr);
            if (!power->busInterest) {
                NVRM_LOG("Cannot monitor NVPCF status");
            } else if (!gDisableNvpcf) {
                power->ppabCall = thread_call_allocate_with_options(
                    ppabWorker, _adapter, THREAD_CALL_PRIORITY_KERNEL, THREAD_CALL_OPTIONS_ONCE);
                if (!power->ppabCall)
                    NVRM_LOG("Cannot allocate Dynamic Boost timer");
            }
            queuePowerEvent(power, PFM_REQ_HNDLR_EVENT_STATUS_CHANGE, true);
        }
    }
    {
        NVScopedLock guard(gRegistryLock);
        _adapter->platformPower = power;
    }
    queuePowerEvent(power);
}

void NVRMOpen::teardownPowerSourceMonitoring() {
    if (!_adapter || !_adapter->platformPower)
        return;
    auto *power = _adapter->platformPower;
    NVScopedLock guard(power->lock);
    power->stopping = true;
    guard.unlock();
    if (power->published)
        power->published->remove();
    if (power->gpuInterest)
        power->gpuInterest->remove();
    if (power->busInterest)
        power->busInterest->remove();
    NVRMOpenRegistry::pausePpab(power);
    guard.lock();
    if (thread_call_cancel(power->call))
        --power->pending;
    while (power->pending)
        IOLockSleep(power->lock, power, THREAD_UNINT);
    guard.unlock();
    NVRMOpenRegistry::removeSourceWatches(power, true);
    OSSafeReleaseNULL(power->gpu);
    {
        NVScopedLock pmGuard(NVRMOpenRegistry::pmTransitionLock);
        if (!_adapter->suspended && !_adapter->nv.is_shutdown && _adapter->rmClientReady)
            NVRMOpenRegistry::restorePowerLimit(_adapter);
        NVScopedLock registryGuard(NVRMOpenRegistry::gRegistryLock);
        _adapter->platformPower = nullptr;
    }
    OSSafeReleaseNULL(power->bus);
    if (power->ppabCall)
        thread_call_free(power->ppabCall);
    thread_call_free(power->call);
    IOLockFree(power->lock);
    IOFree(power, sizeof(*power));
}

// XNU bounds the rounded end page of a physical descriptor to UINT32_MAX.
static constexpr uint64_t kBar1PhysicalLimit = static_cast<uint64_t>(UINT32_MAX) << PAGE_SHIFT;
static constexpr uint64_t kBar1HtStart = 0xFD00000000ULL;
static constexpr uint64_t kBar1HtEnd = 1ULL << 40;
static constexpr uint32_t kPcieConfigBytes = 4096;

struct Bar1HostWindow {
    uint64_t lo;
    uint64_t hi;
};

static uint32_t bar1HostWindows(IOService *start, Bar1HostWindow *outWindows, uint32_t maxWindows) {
    uint32_t count = 0;
    IOService *acpi = nullptr;
    IORegistryEntry *e = start;
    for (int depth = 0; e && depth < 16; ++depth, e = e->getParentEntry(gIOServicePlane)) {
        if (e->metaCast("IOACPIPlatformDevice")) {
            acpi = static_cast<IOService *>(e);
            break;
        }
    }
    if (!acpi || !outWindows || maxWindows == 0) {
        return 0;
    }

    uint32_t a = 0x80000008U, b = 0, c = 0, d = 0;
    __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "=c"(c), "=d"(d));
    const uint32_t physBits = (a & 0xFFU) ? (a & 0xFFU) : 36U;
    const uint64_t ceiling = physBits >= 32U + PAGE_SHIFT ? kBar1PhysicalLimit - 1 : (1ULL << physBits) - 1;

    OSObject *res = nullptr;
    static_cast<IOACPIPlatformDevice *>(acpi)->evaluateObject("_CRS", &res);
    OSData *data = OSDynamicCast(OSData, res);
    if (data) {
        const uint8_t *p = static_cast<const uint8_t *>(data->getBytesNoCopy());
        const uint32_t n = data->getLength();
        uint32_t i = 0;
        auto rd64 = [&](uint32_t o) {
            uint64_t v = 0;
            memcpy(&v, p + o, 8);
            return v;
        };
        while (i < n) {
            const uint8_t tag = p[i];
            if (!(tag & 0x80)) {
                if ((tag & 0x78) == 0x78) {
                    break;
                }
                i += 1 + (tag & 7);
                continue;
            }
            if (i + 3 > n) {
                break;
            }
            const uint32_t len = static_cast<uint32_t>(p[i + 1]) | (static_cast<uint32_t>(p[i + 2]) << 8);
            if (i + 3 + len > n) {
                break;
            }
            if (tag == 0x8A && len >= 43 && p[i + 3] == 0) {
                const uint64_t lo = rd64(i + 14);
                uint64_t hi = rd64(i + 22);
                if (hi > ceiling) {
                    hi = ceiling;
                }
                if (lo >= (1ULL << 32) && hi >= lo && rd64(i + 30) == 0) {
                    if (lo < kBar1HtStart && count < maxWindows) {
                        outWindows[count++] = Bar1HostWindow {lo, hi < kBar1HtStart ? hi : kBar1HtStart - 1};
                    }
                    if (hi >= kBar1HtEnd && count < maxWindows) {
                        outWindows[count++] = Bar1HostWindow {lo > kBar1HtEnd ? lo : kBar1HtEnd, hi};
                    }
                }
            }
            i += 3 + len;
        }
    }
    OSSafeReleaseNULL(res);

    for (uint32_t i = 1; i < count; ++i) {
        for (uint32_t j = i;
             j > 0 && (outWindows[j].hi - outWindows[j].lo) > (outWindows[j - 1].hi - outWindows[j - 1].lo);
             --j) {
            Bar1HostWindow t = outWindows[j];
            outWindows[j] = outWindows[j - 1];
            outWindows[j - 1] = t;
        }
    }
    return count;
}

struct Bar1Move {
    uint8_t reg;
    uint32_t memIndex;
    uint32_t oldLo;
    uint32_t oldHi;
    uint32_t newLo;
    uint32_t newHi;
    uint64_t oldAddr;
    uint64_t oldSize;
    uint64_t newAddr;
    uint64_t newSize;
};

struct Bar1State {
    IOPCIDevice *gpu;
    IOPCIDevice *port;
    uint32_t ctlOff;
    uint32_t oldCtl;
    uint32_t newCtl;
    uint32_t oldPf[3];
    uint32_t newPf[3];
    OSArray *firmwareMemory;
    Bar1Move moves[NV_GPU_NUM_BARS];
    uint32_t count;
    uint64_t oldConsolePhys;
    uint64_t newConsolePhys;
};

static Bar1State gBar1States[kNVRMMaxAdapters] {};

static void bar1ReleaseState(Bar1State &s) {
    OSSafeReleaseNULL(s.firmwareMemory);
    OSSafeReleaseNULL(s.port);
    OSSafeReleaseNULL(s.gpu);
    memset(&s, 0, sizeof(s));
}

static Bar1State *bar1StateForLocked(IOPCIDevice *gpu, bool create) {
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        if (gBar1States[i].gpu == gpu) {
            return &gBar1States[i];
        }
    }
    if (create) {
        for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
            if (!gBar1States[i].gpu) {
                return &gBar1States[i];
            }
        }
    }
    return nullptr;
}

static constexpr uint32_t kBar1MaxSizeCode = 19U;
static constexpr uint32_t kBar1AutoMaxSizeCode = 16U;

static bool bar1ParseArg(uint32_t *mib, bool *useMax) {
    *mib = 0;
    *useMax = false;
    uint8_t buf[8];
    memset(buf, 0xFF, sizeof(buf));
    if (!PE_parse_boot_argn("nvrmbar1", buf, static_cast<int>(sizeof(buf)))) {
        return false;
    }
    if (memcmp(buf, "max", 4) == 0) {
        *useMax = true;
        return true;
    }
    uint64_t val = 0;
    memcpy(&val, buf, sizeof(val));
    if (val && val <= (1ULL << kBar1MaxSizeCode) && !(val & (val - 1)))
        *mib = static_cast<uint32_t>(val);
    return true;
}

static Bar1HostWindow bar1Window(uint32_t range, uint32_t upperBase, uint32_t upperLimit) {
    return {(static_cast<uint64_t>(upperBase) << 32) | ((range & 0xFFF0U) << 16),
            (static_cast<uint64_t>(upperLimit) << 32) | (range & ~kBar1MiBMask) | kBar1MiBMask};
}

static bool bar1RangeBusy(const Bar1State &s, uint64_t lo, uint64_t hi, uint64_t *outConflictLo) {
    *outConflictLo = lo;
    // Failed readback can leave either window in use, independent of the published descriptors.
    for (const auto &other : gBar1States) {
        if (!other.gpu || &other == &s) {
            continue;
        }
        const uint32_t *windows[] {other.oldPf, other.newPf};
        for (const auto *pf : windows) {
            const auto window = bar1Window(pf[0], pf[1], pf[2]);
            if (window.lo <= window.hi && window.lo <= hi && window.hi >= lo) {
                *outConflictLo = window.lo;
                return true;
            }
        }
    }
    OSDictionary *match = IOService::serviceMatching("IOPCIDevice");
    OSIterator *it = match ? IOService::getMatchingServices(match) : nullptr;
    OSSafeReleaseNULL(match);
    if (!it) {
        return true;
    }
    bool busy = false;
    while (OSObject *o = it->getNextObject()) {
        IOPCIDevice *d = OSDynamicCast(IOPCIDevice, o);
        if (!d) {
            continue;
        }
        uint64_t conflictLo = lo;
        for (uint32_t i = 0; i < d->getDeviceMemoryCount() && !busy; ++i) {
            // Even a sibling on this bus can own a range outside the window being moved.
            bool moving = false;
            for (uint32_t j = 0; j < s.count; ++j) {
                moving |= s.gpu == d && s.moves[j].memIndex == i;
            }
            if (moving) {
                continue;
            }
            IODeviceMemory *m = d->getDeviceMemoryWithIndex(i);
            const uint64_t len = m ? m->getLength() : 0;
            if (len) {
                const uint64_t a = m->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone);
                if (!a || a > UINT64_MAX - (len - 1)) {
                    busy = true;
                    conflictLo = 0;
                } else if (a <= hi && a + (len - 1) >= lo) {
                    busy = true;
                    conflictLo = a;
                }
            }
        }
        constexpr uint8_t kHeaderTypeMask = 0x7F;
        constexpr uint8_t kPciBridgeHeader = 1;
        if (!busy && d != s.port && (d->configRead8(kIOPCIConfigHeaderType) & kHeaderTypeMask) == kPciBridgeHeader) {
            const uint32_t pf = d->configRead32(kPCI2PCIPrefetchMemoryRange);
            if ((pf & 0xF) == 1) {
                const auto window = bar1Window(
                    pf, d->configRead32(kPCI2PCIPrefetchUpperBase), d->configRead32(kPCI2PCIPrefetchUpperLimit));
                if (window.lo <= window.hi && window.lo <= hi && window.hi >= lo) {
                    busy = true;
                    conflictLo = window.lo;
                }
            }
        }
        if (busy) {
            *outConflictLo = conflictLo;
            break;
        }
    }
    busy |= !it->isValid();
    it->release();
    return busy;
}

static OSArray *bar1PrepareMemory(const Bar1State &s) {
    OSArray *arr = OSArray::withArray(s.firmwareMemory);
    if (!arr) {
        return nullptr;
    }
    for (uint32_t i = 0; i < s.count; ++i) {
        const auto &m = s.moves[i];
        auto *prev = OSDynamicCast(IOMemoryDescriptor, s.firmwareMemory->getObject(m.memIndex));
        auto *mem = IODeviceMemory::withRange(m.newAddr, static_cast<IOByteCount>(m.newSize));
        if (!prev ||
            !mem ||
            prev->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone) != m.oldAddr ||
            prev->getLength() != m.oldSize) {
            OSSafeReleaseNULL(mem);
            arr->release();
            return nullptr;
        }
        mem->setTag(prev->getTag());
        arr->replaceObject(m.memIndex, mem);
        const bool replaced = arr->getObject(m.memIndex) == mem;
        mem->release();
        if (!replaced) {
            arr->release();
            return nullptr;
        }
    }
    return arr;
}

static constexpr uint32_t kBar1PfTypeMask = 0x000F000FU;
static constexpr uint32_t kBar1Pf64 = 0x00010001U;
static constexpr uint16_t kBar1Decode = kIOPCICommandMemorySpace | kIOPCICommandBusMaster;

static bool bar1Matches(const Bar1State &s, bool wantNew) {
    if (s.gpu->extendedConfigRead32(s.ctlOff) != (wantNew ? s.newCtl : s.oldCtl)) {
        return false;
    }
    for (uint32_t i = 0; i < s.count; ++i) {
        const Bar1Move &m = s.moves[i];
        if ((s.gpu->configRead32(m.reg) & NVRM_PCICFG_BAR_ADDR_MASK) !=
                ((wantNew ? m.newLo : m.oldLo) & NVRM_PCICFG_BAR_ADDR_MASK) ||
            s.gpu->configRead32(m.reg + 4U) != (wantNew ? m.newHi : m.oldHi)) {
            return false;
        }
    }
    const uint32_t *pf = wantNew ? s.newPf : s.oldPf;
    const uint32_t range = s.port->configRead32(kPCI2PCIPrefetchMemoryRange);
    return range != UINT32_MAX &&
           (range & ~kBar1PfTypeMask) == (pf[0] & ~kBar1PfTypeMask) &&
           (range & kBar1Pf64) == kBar1Pf64 &&
           s.port->configRead32(kPCI2PCIPrefetchUpperBase) == pf[1] &&
           s.port->configRead32(kPCI2PCIPrefetchUpperLimit) == pf[2];
}

static bool bar1RestoreCommand(IOPCIDevice *gpu, uint16_t command) {
    gpu->configWrite16(kIOPCIConfigCommand, command);
    const uint16_t readback = gpu->configRead16(kIOPCIConfigCommand);
    return readback != UINT16_MAX && (readback & kBar1Decode) == (command & kBar1Decode);
}

static bool bar1Program(const Bar1State &s, bool wantNew, bool leaveDecodeOff, uint16_t *command = nullptr) {
    const uint16_t current = s.gpu->configRead16(kIOPCIConfigCommand);
    if (command && wantNew)
        *command = current;
    if (current == UINT16_MAX)
        return false;
    // A refused decode disable can change just one command bit and leave both apertures intact.
    if (command && !wantNew && !leaveDecodeOff && bar1Matches(s, false))
        return (current & kBar1Decode) == (*command & kBar1Decode) || bar1RestoreCommand(s.gpu, *command);
    s.gpu->configWrite16(kIOPCIConfigCommand, current & ~kBar1Decode);
    if (s.gpu->configRead16(kIOPCIConfigCommand) & kBar1Decode)
        return false;
    s.gpu->extendedConfigWrite32(s.ctlOff, wantNew ? s.newCtl : s.oldCtl);
    for (uint32_t i = 0; i < s.count; ++i) {
        const Bar1Move &m = s.moves[i];
        s.gpu->configWrite32(m.reg, wantNew ? m.newLo : m.oldLo);
        s.gpu->configWrite32(m.reg + 4U, wantNew ? m.newHi : m.oldHi);
    }
    if (memcmp(s.oldPf, s.newPf, sizeof(s.oldPf)) != 0) {
        const uint32_t *pf = wantNew ? s.newPf : s.oldPf;
        // Keep the bridge closed until both halves of the new limit are in place.
        s.port->configWrite32(kPCI2PCIPrefetchUpperBase, UINT32_MAX);
        s.port->configWrite32(kPCI2PCIPrefetchUpperLimit, 0);
        s.port->configWrite32(kPCI2PCIPrefetchMemoryRange, pf[0]);
        s.port->configWrite32(kPCI2PCIPrefetchUpperLimit, pf[2]);
        s.port->configWrite32(kPCI2PCIPrefetchUpperBase, pf[1]);
    }
    if (!bar1Matches(s, wantNew))
        return false;
    return leaveDecodeOff || bar1RestoreCommand(s.gpu, command ? *command : current);
}

static bool bar1SetConsoleBase(IOPlatformExpert *pe, PE_Video &info, uint64_t phys) {
    info.v_baseAddr = static_cast<unsigned long>(phys | 1ULL);
    return pe->setConsoleInfo(&info, kPEBaseAddressChange) == kIOReturnSuccess &&
           pe->getConsoleInfo(&info) == kIOReturnSuccess &&
           info.v_baseAddr == (phys | 1ULL);
}

static bool reacquireBootConsole(IOPlatformExpert *pe) {
    if (pe->setConsoleInfo(nullptr, kPEEnableScreen) != kIOReturnSuccess ||
        pe->setConsoleInfo(nullptr, kPEAcquireScreen) != kIOReturnSuccess) {
        return false;
    }
    gBootConsoleHeld = false;
    return true;
}

static bool bar1Rollback(Bar1State &s, bool handedOff, uint16_t *command, bool forShutdown = false) {
    // An unreadable initial command stopped programming before the first config write.
    if ((!command || *command != UINT16_MAX) && !bar1Program(s, false, forShutdown, command))
        return false;
    if (s.gpu->getDeviceMemory() != s.firmwareMemory) {
        s.gpu->setDeviceMemory(s.firmwareMemory);
        if (s.gpu->getDeviceMemory() != s.firmwareMemory)
            return false;
    }
    if (!s.oldConsolePhys) {
        return true;
    }
    if (handedOff) {
        gBootConsoleHeld = false;
        return true;
    }
    auto *pe = IOService::getPlatform();
    PE_Video con {};
    uint64_t phys = 0;
    if (!pe || !readBootConsolePhysical(&con, &phys)) {
        return false;
    }
    if (phys != s.oldConsolePhys && (phys != s.newConsolePhys || !bar1SetConsoleBase(pe, con, s.oldConsolePhys))) {
        return false;
    }
    return reacquireBootConsole(pe);
}

static Bar1Result bar1Reject(const char *reason, Bar1Result result = Bar1Result::Skipped) {
    NVRM_LOG("nvrmbar1 rejected: %s", reason);
    return result;
}

static Bar1Result bar1Commit(Bar1State &s, OSArray *replacement, bool ownsBootConsole) {
    IOPlatformExpert *pe = IOService::getPlatform();
    PE_Video con {};
    uint64_t phys = 0;
    if (pe && readBootConsolePhysical(&con, &phys)) {
        for (uint32_t i = 0; i < s.count; ++i) {
            const auto &m = s.moves[i];
            if (phys < m.oldAddr || phys - m.oldAddr >= m.oldSize) {
                continue;
            }
            const uint64_t available = m.oldSize - (phys - m.oldAddr);
            if (!ownsBootConsole ||
                gBootConsoleHeld ||
                gRmConsoleDisableDepth ||
                !con.v_rowBytes ||
                con.v_height > available / con.v_rowBytes ||
                con.v_height > (UINT32_MAX - PAGE_MASK) / con.v_rowBytes) {
                return bar1Reject("console ownership, hold or extent invalid");
            }
            s.oldConsolePhys = phys;
            s.newConsolePhys = m.newAddr + (phys - m.oldAddr);
            break;
        }
    } else if (ownsBootConsole) {
        return bar1Reject("owned console no longer readable");
    }

    if (s.gpu->getDeviceMemory() != s.firmwareMemory || !bar1Matches(s, false)) {
        return bar1Reject("PCI layout or descriptors changed");
    }
    if (s.oldConsolePhys) {
        // Release stops userspace progress updates while the old mapping is still valid.
        if (pe->setConsoleInfo(nullptr, kPEReleaseScreen) != kIOReturnSuccess) {
            return bar1Reject("console release failed");
        }
        gBootConsoleHeld = true;
        if (pe->setConsoleInfo(nullptr, kPEDisableScreen) != kIOReturnSuccess) {
            return reacquireBootConsole(pe) ? bar1Reject("console disable failed, reacquired")
                                            : bar1Reject("console disable and reacquire failed", Bar1Result::Failed);
        }
        // Drain the last progress-meter writes before disabling PCI memory decode.
        __asm__ volatile("sfence" ::: "memory");
    }
    uint16_t command = 0;
    bool ok = bar1Program(s, true, false, &command);
    if (ok) {
        s.gpu->setDeviceMemory(replacement);
        ok = s.gpu->getDeviceMemory() == replacement;
    }
    if (ok && s.oldConsolePhys) {
        ok = bar1SetConsoleBase(pe, con, s.newConsolePhys);
    }
    if (!ok) {
        const bool restored = bar1Rollback(s, false, &command);
        // Command readback can fail after the new BARs latched but before descriptor publication.
        if (!restored && s.gpu->getDeviceMemory() != replacement && bar1Matches(s, true)) {
            s.gpu->setDeviceMemory(replacement);
        }
        return restored ? bar1Reject("relocation failed, firmware rollback verified")
                        : bar1Reject("relocation and firmware rollback failed", Bar1Result::Failed);
    }
    return s.oldConsolePhys ? Bar1Result::ConsoleMoved : Bar1Result::Resized;
}

static constexpr uint32_t kRebarCapability = 0x15U;
static constexpr uint32_t kRebarEntryBytes = 2U * sizeof(uint32_t);
static constexpr uint32_t kRebarFirstControl = kRebarEntryBytes;
static constexpr uint32_t kRebarCountShift = 5U;
static constexpr uint32_t kRebarIndexMask = 7U;
static constexpr uint32_t kBarTypeMask = NVRM_PCICFG_BAR_REQTYPE_MASK | NVRM_PCICFG_BAR_MEMTYPE_MASK;
static constexpr uint32_t kBarPrefetchable = 1U << 3;
static constexpr uint32_t kBar1MaxHostWindows = 8;
static constexpr uint32_t kBar1MaxPlacementAttempts = 64;
static constexpr uint32_t kRebarSizeShift = 8U;
static constexpr uint32_t kRebarSizeMask = 0x3FU;
static constexpr uint32_t kRebarSupportedShift = 4U;
static constexpr uint32_t kPcieExtStart = 0x100;
static constexpr uint32_t kPcieExtVersionMask = 0xF0000U;
static constexpr uint32_t kPcieExtNextShift = 20U;

enum class Bar1RebarStatus { Absent, Valid, Invalid };

struct Bar1Rebar {
    uint16_t offset;
    uint32_t control;
    uint32_t sizes;
};

static Bar1RebarStatus bar1DiscoverRebar(IOPCIDevice *gpu, uint64_t length, Bar1Rebar &bar) {
    constexpr uint32_t kMinCapabilityBytes = 2U * sizeof(uint32_t);
    constexpr uint32_t kMaxHops = (kPcieConfigBytes - kPcieExtStart) / kMinCapabilityBytes;
    uint32_t rebar = 0;
    uint32_t limit = kPcieConfigBytes;
    uint32_t off = kPcieExtStart;
    for (uint32_t hops = 0; off; ++hops) {
        if (hops == kMaxHops || off < kPcieExtStart || off % sizeof(uint32_t))
            return Bar1RebarStatus::Invalid;
        const uint32_t header = gpu->extendedConfigRead32(off);
        if (!header && !hops)
            return Bar1RebarStatus::Absent;
        const uint16_t id = static_cast<uint16_t>(header);
        // VFIO can mask the first capability with a Null header that still links to the next one.
        if (id == UINT16_MAX || (!(header & kPcieExtVersionMask) && (hops || id)))
            return Bar1RebarStatus::Invalid;
        if (id == kRebarCapability) {
            if (rebar)
                return Bar1RebarStatus::Invalid;
            rebar = off;
        }
        off = header >> kPcieExtNextShift;
        if (rebar && off > rebar && off < limit)
            limit = off;
    }
    if (!rebar)
        return Bar1RebarStatus::Absent;
    uint32_t offset = rebar + kRebarFirstControl;
    if (offset >= limit)
        return Bar1RebarStatus::Invalid;
    uint32_t control = gpu->extendedConfigRead32(offset);
    const uint32_t count = (control >> kRebarCountShift) & kRebarIndexMask;
    if (!count || count > NVRM_PCICFG_NUM_BARS || offset + (count - 1U) * kRebarEntryBytes >= limit)
        return Bar1RebarStatus::Invalid;
    uint32_t seen = 0;
    for (uint32_t i = 0; i < count; ++i, offset += kRebarEntryBytes) {
        if (i)
            control = gpu->extendedConfigRead32(offset);
        const uint32_t index = control & kRebarIndexMask;
        const uint32_t cap = gpu->extendedConfigRead32(offset - sizeof(uint32_t));
        const uint32_t sizes = cap >> kRebarSupportedShift;
        const uint32_t code = (control >> kRebarSizeShift) & kRebarSizeMask;
        if (index >= NVRM_PCICFG_NUM_BARS || (seen & (1U << index)) || cap == UINT32_MAX || !(sizes & (1ULL << code)))
            return Bar1RebarStatus::Invalid;
        seen |= 1U << index;
        if (index == NV_GPU_BAR_INDEX_FB) {
            if ((kBar1MiB << code) != length)
                return Bar1RebarStatus::Invalid;
            bar = Bar1Rebar {static_cast<uint16_t>(offset), control, sizes};
        }
    }
    return bar.offset ? Bar1RebarStatus::Valid : Bar1RebarStatus::Absent;
}

static const char *bar1Plan(Bar1State &s, const Bar1Rebar &bar, uint32_t mib, bool useMax) {
    auto *gpu = s.gpu;
    s.ctlOff = bar.offset;
    s.oldCtl = bar.control;
    const uint32_t curK = (bar.control >> kRebarSizeShift) & kRebarSizeMask;
    const uint32_t hiBit = useMax ? kBar1AutoMaxSizeCode : static_cast<uint32_t>(__builtin_ctz(mib));
    const uint32_t loBit = useMax ? curK + 1U : hiBit;
    const uint32_t sizes = bar.sizes & ((1U << (hiBit + 1U)) - 1U);
    if (!(sizes >> loBit))
        return useMax ? nullptr : "requested size unsupported by Resizable BAR capability";
    if ((gpu->configRead32(kIOPCIConfigBaseAddress1) & kBarTypeMask) != NVRM_PCICFG_BAR_MEMTYPE_64BIT) {
        return "BAR1 is not a 64-bit memory BAR";
    }

    IORegistryEntry *bridge = gpu->getParentEntry(gIOServicePlane);
    s.port = bridge ? OSDynamicCast(IOPCIDevice, bridge->getParentEntry(gIOServicePlane)) : nullptr;
    UInt8 pcie = 0;
    if (!s.port ||
        !s.port->findPCICapability(static_cast<UInt8>(kIOPCICapabilityIDPCIExpress), &pcie) ||
        !pcie ||
        ((s.port->configRead16(pcie + 2) >> 4) & 0xFU) != 4U) {
        return "parent is not a PCIe root port";
    }
    const uint32_t buses = s.port->configRead32(kPCI2PCIPrimaryBus);
    if (((buses >> 8) & 0xFFU) != gpu->getBusNumber() || ((buses >> 16) & 0xFFU) != gpu->getBusNumber()) {
        return "root port buses are shared";
    }
    s.oldPf[0] = s.port->configRead32(kPCI2PCIPrefetchMemoryRange);
    s.oldPf[1] = s.port->configRead32(kPCI2PCIPrefetchUpperBase);
    s.oldPf[2] = s.port->configRead32(kPCI2PCIPrefetchUpperLimit);
    if ((s.oldPf[0] & kBar1PfTypeMask) != kBar1Pf64) {
        return "root port prefetchable window is not 64-bit";
    }
    const auto pf = bar1Window(s.oldPf[0], s.oldPf[1], s.oldPf[2]);
    const bool pfActive = pf.lo <= pf.hi;
    const auto window = pfActive ? pf : bar1Window(s.port->configRead32(kPCI2PCIMemoryRange), 0, 0);

    Bar1HostWindow windows[kBar1MaxHostWindows] {};
    const uint32_t winCount = bar1HostWindows(gpu, windows, kBar1MaxHostWindows);
    if (winCount == 0) {
        return "host bridge has no 64-bit window";
    }

    const char *unsafeLayout = nullptr;
    OSIterator *it = bridge->getChildIterator(gIOServicePlane);
    if (!it)
        return "cannot enumerate sibling functions";
    while (OSObject *o = it->getNextObject()) {
        IOPCIDevice *f = OSDynamicCast(IOPCIDevice, o);
        if (!f) {
            continue;
        }
        // When UEFI left the 64-bit prefetchable window disabled, relocate only GPU 64-bit prefetchable BARs.
        if (!pfActive && f != gpu) {
            continue;
        }
        // A published sibling range still owns forwarding even if its BAR is no longer readable.
        for (uint32_t i = 0; i < f->getDeviceMemoryCount(); ++i) {
            auto *mem = f->getDeviceMemoryWithIndex(i);
            if (!mem || !mem->getLength()) {
                unsafeLayout = "invalid PCI BAR descriptor";
                break;
            }
            const uint64_t addr = mem->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone),
                           end = addr + mem->getLength() - 1;
            if (!addr || end < addr) {
                unsafeLayout = "invalid PCI BAR extent";
                break;
            }
            if (addr > window.hi || end < window.lo)
                continue;
            if (f != gpu) {
                unsafeLayout = "sibling function would lose forwarding";
                break;
            }
            const auto reg = static_cast<uint8_t>(mem->getTag());
            if (!pfActive && reg == kBar1ExpansionROMTag)
                continue;
            if (reg < kIOPCIConfigBaseAddress0 || reg > kIOPCIConfigBaseAddress5 || reg % sizeof(uint32_t)) {
                unsafeLayout = "invalid BAR descriptor tag";
                break;
            }
        }
        if (unsafeLayout)
            break;
        for (uint32_t reg = kIOPCIConfigBaseAddress0; reg <= kIOPCIConfigBaseAddress5; reg += sizeof(uint32_t)) {
            const uint32_t lo = f->configRead32(reg);
            if (lo == UINT32_MAX) {
                unsafeLayout = "unreadable PCI BAR";
                break;
            }
            if ((lo & kBarTypeMask) != NVRM_PCICFG_BAR_MEMTYPE_64BIT) {
                // A 32-bit BAR would lose forwarding if we moved its bridge window above 4 GiB.
                const uint32_t base32 = lo & NVRM_PCICFG_BAR_ADDR_MASK;
                if (pfActive &&
                    (lo & NVRM_PCICFG_BAR_REQTYPE_MASK) == NVRM_PCICFG_BAR_REQTYPE_MEMORY &&
                    base32 &&
                    base32 >= window.lo &&
                    base32 <= window.hi) {
                    unsafeLayout = "32-bit BAR would lose forwarding";
                    break;
                }
                continue;
            }
            if (reg == kIOPCIConfigBaseAddress5) {
                unsafeLayout = "truncated 64-bit PCI BAR";
                break;
            }
            const uint32_t hi = f->configRead32(reg + sizeof(uint32_t));
            if (hi == UINT32_MAX) {
                unsafeLayout = "unreadable PCI BAR upper word";
                break;
            }
            const uint64_t addr = (static_cast<uint64_t>(hi) << 32) | (lo & NVRM_PCICFG_BAR_ADDR_MASK);
            reg += sizeof(uint32_t);
            if (addr < window.lo || addr > window.hi || (!pfActive && !(lo & kBarPrefetchable))) {
                continue;
            }
            // Only our open GPU stays under driver ownership through firmware restore.
            if (f != gpu) {
                unsafeLayout = "sibling function would lose forwarding";
                break;
            }
            if (s.count == sizeof(s.moves) / sizeof(s.moves[0])) {
                unsafeLayout = "too many GPU BARs to relocate";
                break;
            }
            Bar1Move &m = s.moves[s.count];
            m.reg = static_cast<uint8_t>(reg - sizeof(uint32_t));
            m.oldLo = lo;
            m.oldHi = hi;
            m.oldAddr = addr;
            m.memIndex = UINT32_MAX;
            for (uint32_t i = 0; i < f->getDeviceMemoryCount(); ++i) {
                IODeviceMemory *mem = f->getDeviceMemoryWithIndex(i);
                if (mem &&
                    static_cast<uint8_t>(mem->getTag()) == m.reg &&
                    mem->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone) == addr) {
                    if (m.memIndex != UINT32_MAX) {
                        unsafeLayout = "duplicate BAR descriptor";
                        break;
                    }
                    m.memIndex = i;
                    m.oldSize = mem->getLength();
                    m.newSize = m.oldSize;
                }
            }
            if (unsafeLayout)
                break;
            if (!m.oldSize ||
                (m.oldSize & (m.oldSize - 1)) ||
                m.oldSize - 1 > window.hi - addr ||
                m.oldSize > kBar1PhysicalLimit ||
                (addr & (m.oldSize - 1))) {
                unsafeLayout = "invalid BAR memory descriptor or extent";
                break;
            }
            ++s.count;
        }
        if (unsafeLayout) {
            break;
        }
    }
    if (!it->isValid())
        unsafeLayout = "sibling enumeration changed";
    it->release();
    if (unsafeLayout)
        return unsafeLayout;

    bool haveBar1 = false;
    for (uint32_t i = 0; i < s.count; ++i) {
        if (s.moves[i].reg == kIOPCIConfigBaseAddress1) {
            if (s.moves[i].oldSize != (kBar1MiB << curK))
                return "BAR1 descriptor changed during planning";
            haveBar1 = true;
        }
    }
    if (!haveBar1)
        return "BAR1 is outside the root port window";
    uint32_t k = 0;
    uint64_t span = 0;
    uint64_t base = 0;
    bool placed = false;
    for (uint32_t candK = hiBit; candK >= loBit; --candK) {
        if (!(sizes & (1U << candK))) {
            continue;
        }
        const uint64_t candSize = 1ULL << (kBar1MiBShift + candK);
        for (uint32_t i = 0; i < s.count; ++i) {
            if (s.moves[i].reg == kIOPCIConfigBaseAddress1) {
                s.moves[i].newSize = candSize;
            }
        }
        for (uint32_t i = 1; i < s.count; ++i) {
            for (uint32_t j = i; j > 0 && s.moves[j].newSize > s.moves[j - 1].newSize; --j) {
                Bar1Move t = s.moves[j];
                s.moves[j] = s.moves[j - 1];
                s.moves[j - 1] = t;
            }
        }
        uint64_t candSpan = 0;
        for (uint32_t i = 0; i < s.count; ++i) {
            candSpan = (candSpan + s.moves[i].newSize - 1) & ~(s.moves[i].newSize - 1);
            s.moves[i].newAddr = candSpan;
            candSpan += s.moves[i].newSize;
        }
        candSpan = (candSpan + kBar1MiBMask) & ~kBar1MiBMask;
        const uint64_t align = s.moves[0].newSize > kBar1MiB ? s.moves[0].newSize : kBar1MiB;

        for (uint32_t w = 0; w < winCount && !placed; ++w) {
            const uint64_t wMin = windows[w].lo;
            const uint64_t wMax = windows[w].hi;
            if (wMax - wMin + 1 < candSpan) {
                continue;
            }
            uint64_t candBase = ((wMax + 1 - candSpan) / align) * align;
            for (uint32_t tries = 0; tries < kBar1MaxPlacementAttempts && candBase >= wMin; ++tries) {
                uint64_t conflictLo = candBase;
                if (!bar1RangeBusy(s, candBase, candBase + candSpan - 1, &conflictLo)) {
                    k = candK;
                    span = candSpan;
                    base = candBase;
                    placed = true;
                    break;
                }
                if (conflictLo < candSpan) {
                    break;
                }
                candBase = ((conflictLo - candSpan) / align) * align;
            }
        }
        if (placed) {
            break;
        }
    }
    if (!placed) {
        return "no free 64-bit host range fits requested BAR1 size";
    }

    s.newCtl = (s.oldCtl & ~(kRebarSizeMask << kRebarSizeShift)) | (k << kRebarSizeShift);
    for (uint32_t i = 0; i < s.count; ++i) {
        Bar1Move &m = s.moves[i];
        m.newAddr += base;
        m.newLo =
            (static_cast<uint32_t>(m.newAddr) & NVRM_PCICFG_BAR_ADDR_MASK) | (m.oldLo & ~NVRM_PCICFG_BAR_ADDR_MASK);
        m.newHi = static_cast<uint32_t>(m.newAddr >> 32);
    }
    const uint64_t pfLimit = base + span - 1;
    s.newPf[0] =
        static_cast<uint32_t>((base >> 16) & 0xFFF0U) | static_cast<uint32_t>(pfLimit & ~kBar1MiBMask) | kBar1Pf64;
    s.newPf[1] = static_cast<uint32_t>(base >> 32);
    s.newPf[2] = static_cast<uint32_t>(pfLimit >> 32);

    return nullptr;
}

static Bar1Result bar1Resize(NVRMOpenAdapter *adapter) {
    uint32_t mib = 0;
    bool useMax = false;
    NVScopedLock bar1Guard(gBar1Lock);
    auto *gpu = adapter->pciDevice;
    Bar1State *s = gBar1Lock ? bar1StateForLocked(gpu, true) : nullptr;
    if (s && s->gpu)
        return bar1Reject("previous firmware rollback incomplete", Bar1Result::Failed);
    Bar1Rebar bar {};
    const auto status = bar1DiscoverRebar(gpu, adapter->info.bar1Length, bar);
    if (status == Bar1RebarStatus::Invalid) {
        NVRM_LOG("BAR1 capability or control is invalid or disagrees with the PCI descriptor");
        return Bar1Result::Failed;
    }
    adapter->bar1RebarControl = bar.offset;
    if (!bar1ParseArg(&mib, &useMax))
        return Bar1Result::Skipped;
    if (!useMax && !mib)
        return bar1Reject("expected max or a power-of-two MiB value");
    NVRM_DBG("BAR1 request max=%u MiB=%u original=%llu MiB", useMax, mib, adapter->info.bar1Length >> kBar1MiBShift);
    if (!gBar1Lock || !gConsoleAccessLock)
        return bar1Reject("relocation locks unavailable");
    if (!s)
        return bar1Reject("no free relocation state slot");
    const uint64_t requested = static_cast<uint64_t>(mib) << kBar1MiBShift;
    if (!useMax && adapter->info.bar1Length > requested)
        return bar1Reject("shrinking an existing BAR1 window is unsupported");
    if (!useMax && adapter->info.bar1Length == requested) {
        NVRM_DBG("BAR1 request already satisfied");
        return Bar1Result::Skipped;
    }
    if (status == Bar1RebarStatus::Absent)
        return bar1Reject("no Resizable BAR entry for BAR1");
    s->gpu = gpu;
    const char *reason = bar1Plan(*s, bar, mib, useMax);
    if (!reason && !s->count) {
        memset(s, 0, sizeof(*s));
        NVRM_DBG("BAR1 already at maximum supported size");
        return Bar1Result::Skipped;
    }
    if (!reason)
        s->firmwareMemory = gpu->getDeviceMemory();
    if (!s->firmwareMemory) {
        memset(s, 0, sizeof(*s));
        return bar1Reject(reason ? reason : "missing firmware memory descriptors");
    }
    gpu->retain();
    s->port->retain();
    s->firmwareMemory->retain();
    Bar1Result result = Bar1Result::Skipped;
    if (OSArray *replacement = bar1PrepareMemory(*s)) {
        NVScopedLock consoleGuard(gConsoleAccessLock);
        result = bar1Commit(*s, replacement, NVRMOpenRegistry::classifyBootConsole(adapter).owned());
        replacement->release();
    } else {
        result = bar1Reject("replacement descriptor allocation or validation failed");
    }
    if (result == Bar1Result::Skipped) {
        bar1ReleaseState(*s);
    }
    return result;
}

bool NVRMOpen::prepareBar1(bool &consoleMoved) {
    const auto resize = bar1Resize(_adapter);
    if (resize == Bar1Result::Failed)
        return false;
    consoleMoved = resize == Bar1Result::ConsoleMoved;
    if (resize == Bar1Result::Skipped)
        return true;
    _bar1Resized = true;
    if (!probePciBars(nullptr, nullptr)) {
        NVRM_LOG("Failed to refresh PCI BARs after BAR1 resize");
        return false;
    }
    NVRM_DBG("BAR1 relocated PCI=%llu MiB consoleMoved=%u", _adapter->info.bar1Length >> kBar1MiBShift, consoleMoved);
    return true;
}

static bool bar1NativeMatches(const NVRMOpenAdapter *adapter) {
    Bar1Rebar bar {};
    return bar1DiscoverRebar(adapter->pciDevice, adapter->info.bar1Length, bar) != Bar1RebarStatus::Invalid &&
           bar.offset == adapter->bar1RebarControl;
}

static bool bar1Reapply(const NVRMOpenAdapter *adapter, bool allowReprogram) {
    auto *gpu = adapter->pciDevice;
    const uint32_t expected = (static_cast<uint32_t>(adapter->info.pciDeviceId) << 16) | adapter->info.pciVendorId;
    if (!gpu || !NVRMOpenRegistry::waitPciIdentity(gpu, expected) || !NVRMOpenRegistry::pciInD0(gpu))
        return false;
    NVScopedLock bar1Guard(gBar1Lock);
    const auto *state = bar1StateForLocked(gpu, false);
    // PCI power management restores the BAR bases but not the Resizable BAR control.
    if (!state && !bar1NativeMatches(adapter))
        return false;
    if (state && !bar1Matches(*state, true)) {
        if (!allowReprogram || !bar1Program(*state, true, true))
            return false;
    }

    // The CPU mappings survive standby even when the endpoint has lost its BARs.
    for (const auto &bar : adapter->nv.bars) {
        if (!bar.size) {
            continue;
        }
        const uint32_t low = gpu->configRead32(bar.offset);
        if ((low & NVRM_PCICFG_BAR_REQTYPE_MASK) != NVRM_PCICFG_BAR_REQTYPE_MEMORY) {
            return false;
        }
        uint64_t address = low & NVRM_PCICFG_BAR_ADDR_MASK;
        if ((low & NVRM_PCICFG_BAR_MEMTYPE_MASK) == NVRM_PCICFG_BAR_MEMTYPE_64BIT) {
            address |= static_cast<uint64_t>(gpu->configRead32(bar.offset + sizeof(low))) << 32;
        }
        if (address != bar.cpu_address) {
            return false;
        }
    }
    if (adapter->nv.flags & NV_FLAG_USES_MSI) {
        constexpr int kMessagedX = 1U << 17;
        constexpr uint16_t kMsiEnable = 1U;
        constexpr uint16_t kMsixEnable = 1U << 15;
        constexpr uint16_t kMsixFunctionMask = 1U << 14;
        int type = 0;
        if (!adapter->intrCount ||
            !adapter->intrSources[0] ||
            gpu->getInterruptType(adapter->intrSources[0]->getIntIndex(), &type) != kIOReturnSuccess ||
            !(type & kIOInterruptTypePCIMessaged)) {
            return false;
        }
        const bool msix = type & kMessagedX;
        UInt8 offset = 0;
        if (!gpu->findPCICapability(msix ? kIOPCIMSIXCapability : kIOPCIMSICapability, &offset) || !offset) {
            return false;
        }
        const uint16_t control = gpu->configRead16(offset + sizeof(uint16_t));
        if (control == UINT16_MAX ||
            !(control & (msix ? kMsixEnable : kMsiEnable)) ||
            (msix && (control & kMsixFunctionMask))) {
            return false;
        }
    }
    gpu->setMemoryEnable(true);
    gpu->setBusMasterEnable(true);
    const uint16_t command = gpu->configRead16(kIOPCIConfigCommand);
    return command != UINT16_MAX && (command & kBar1Decode) == kBar1Decode;
}

static void bar1RestoreFirmware(IOPCIDevice *gpu, bool forShutdown, bool handedOff) {
    if (!gBar1Lock) {
        return;
    }
    NVScopedLock bar1Guard(gBar1Lock);
    Bar1State *s = bar1StateForLocked(gpu, false);
    if (!s) {
        return;
    }
    NVScopedLock consoleGuard(gConsoleAccessLock);
    if (!bar1Rollback(*s, handedOff, nullptr, forShutdown)) {
        NVRM_LOG("BAR1: firmware restore failed, retaining reserved windows");
        return;
    }
    bar1ReleaseState(*s);
}

bool NVRMOpen::probePciBars(uint32_t *outPmcBoot0, uint32_t *outPmcBoot42) {
    static const UInt8 kBarRegs[NV_GPU_NUM_BARS] {
        kIOPCIConfigBaseAddress0,
        kIOPCIConfigBaseAddress1,
        kIOPCIConfigBaseAddress3,
    };

    // Leave bars[].map/map_u NULL so OGKM owns BAR0 via RmSetupRegisters() and avoids bulk-mapping BAR1.
    for (uint32_t i = 0; i < NV_GPU_NUM_BARS; ++i) {
        IODeviceMemory *mem = _pciDevice->getDeviceMemoryWithRegister(kBarRegs[i]);
        const uint64_t size = mem ? mem->getLength() : 0;
        const uint64_t addr = size ? mem->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone) : 0;
        if (!addr || !size) {
            if (i == NV_GPU_BAR_INDEX_REGS || i == NV_GPU_BAR_INDEX_FB) {
                return false;
            }
            _adapter->nv.bars[i] = nv_aperture_t {};
            continue;
        }
        nv_aperture_t *ap = &_adapter->nv.bars[i];
        ap->cpu_address = addr;
        ap->size = size;
        ap->offset = kBarRegs[i];
        ap->map = nullptr;
        ap->map_u = nullptr;
    }

    _adapter->nv.regs = &_adapter->nv.bars[NV_GPU_BAR_INDEX_REGS];
    _adapter->nv.fb = &_adapter->nv.bars[NV_GPU_BAR_INDEX_FB];
    _adapter->info.bar0PhysAddr = _adapter->nv.bars[NV_GPU_BAR_INDEX_REGS].cpu_address;
    _adapter->info.bar0Length = _adapter->nv.bars[NV_GPU_BAR_INDEX_REGS].size;
    _adapter->info.bar1PhysAddr = _adapter->nv.bars[NV_GPU_BAR_INDEX_FB].cpu_address;
    _adapter->info.bar1Length = _adapter->nv.bars[NV_GPU_BAR_INDEX_FB].size;
    _adapter->info.bar2PhysAddr = _adapter->nv.bars[NV_GPU_BAR_INDEX_IMEM].cpu_address;
    _adapter->info.bar2Length = _adapter->nv.bars[NV_GPU_BAR_INDEX_IMEM].size;

    if (outPmcBoot0 != nullptr || outPmcBoot42 != nullptr) {
        if (outPmcBoot0 != nullptr)
            *outPmcBoot0 = 0;
        if (outPmcBoot42 != nullptr)
            *outPmcBoot42 = 0;
        IOMemoryMap *regPage = _pciDevice->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0, kIOMapInhibitCache);
        if (regPage == nullptr) {
            return false;
        }
        const auto *regs = reinterpret_cast<const volatile uint32_t *>(regPage->getVirtualAddress());
        const bool readable = regs && regPage->getLength() >= sizeof(uint32_t);
        if (readable) {
            if (outPmcBoot0 != nullptr) {
                *outPmcBoot0 = regs[0];
            }
            // NV_PMC_BOOT_42 resides at BAR0 + 0xA00.
            if (outPmcBoot42 != nullptr && regPage->getLength() >= 0xA04U) {
                *outPmcBoot42 = regs[0xA00U / sizeof(uint32_t)];
            }
        }
        regPage->release();
        if (!readable) {
            return false;
        }
    }
    return true;
}

void NVRMOpen::clearPciBars() {
    if (_adapter == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < NV_GPU_NUM_BARS; ++i) {
        memset(&_adapter->nv.bars[i], 0, sizeof(nv_aperture_t));
    }
    _adapter->nv.regs = nullptr;
    _adapter->nv.fb = nullptr;
}

bool NVRMOpen::setupInterrupts() {
    int msiIndex = -1;
    for (int idx = 0; idx < 16; ++idx) {
        int intrType = 0;
        if (_pciDevice->getInterruptType(idx, &intrType) != kIOReturnSuccess) {
            break;
        }
        if ((intrType & kIOInterruptTypePCIMessaged) != 0) {
            msiIndex = idx;
            break;
        }
    }

    const int selectedIdx = (msiIndex >= 0) ? msiIndex : 0;
    if (msiIndex >= 0) {
        _adapter->nv.flags |= NV_FLAG_USES_MSI;
    }

    IOFilterInterruptEventSource *src = IOFilterInterruptEventSource::filterInterruptEventSource(
        this, &NVRMOpen::interruptHandler, &NVRMOpen::interruptFilter, _pciDevice, selectedIdx);
    if (src == nullptr) {
        return false;
    }
    if (_adapter->workLoop->addEventSource(src) != kIOReturnSuccess) {
        src->release();
        return false;
    }
    _adapter->intrSources[0] = src;
    _adapter->intrCount = 1;
    src->enable();

    _adapter->rcTimer = IOTimerEventSource::timerEventSource(this, &NVRMOpen::rcTimerHandler);
    if (!_adapter->rcTimer || _adapter->workLoop->addEventSource(_adapter->rcTimer) != kIOReturnSuccess) {
        OSSafeReleaseNULL(_adapter->rcTimer);
        return false;
    }
    return true;
}

void NVRMOpen::teardownInterrupts() {
    if (_adapter == nullptr) {
        return;
    }
    if (_adapter->rcTimer != nullptr) {
        _adapter->rcTimer->cancelTimeout();
        if (_adapter->workLoop != nullptr) {
            _adapter->workLoop->removeEventSource(_adapter->rcTimer);
        }
        OSSafeReleaseNULL(_adapter->rcTimer);
    }
    for (uint32_t i = 0; i < _adapter->intrCount; ++i) {
        if (_adapter->intrSources[i] != nullptr) {
            _adapter->intrSources[i]->disable();
            if (_adapter->workLoop != nullptr) {
                _adapter->workLoop->removeEventSource(_adapter->intrSources[i]);
            }
            OSSafeReleaseNULL(_adapter->intrSources[i]);
        }
    }
    _adapter->intrCount = 0;
}

bool NVRMOpen::interruptFilter(OSObject *owner, IOFilterInterruptEventSource *sender) {
    (void)sender;
    auto *self = OSDynamicCast(NVRMOpen, owner);
    // Allow interrupts as soon as RM private state and event locks exist so GSP boot RPCs work.
    if (self == nullptr || self->_adapter == nullptr || !self->_adapter->rmPrivateInit) {
        return false;
    }
    NvU32 needBottomHalf = 0;
    const NvBool handled = rm_isr(nullptr, &self->_adapter->nv, &needBottomHalf);
    if (handled && needBottomHalf) {
        __atomic_store_n(&self->_adapter->rmBottomHalfPending, true, __ATOMIC_RELEASE);
        return true;
    }
    return __atomic_load_n(&self->_adapter->runtime.idlePokeFromInterrupt, __ATOMIC_ACQUIRE);
}

void NVRMOpen::interruptHandler(OSObject *owner, IOInterruptEventSource *sender, int count) {
    (void)count;
    auto *self = OSDynamicCast(NVRMOpen, owner);
    if (!sender->isEnabled() || self == nullptr || self->_adapter == nullptr || !self->_adapter->rmPrivateInit) {
        return;
    }
    auto *adapter = self->_adapter;
    if (__atomic_exchange_n(&adapter->rmBottomHalfPending, false, __ATOMIC_ACQ_REL)) {
        rm_isr_bh(nullptr, &adapter->nv);
        rm_isr_bh_unlocked(nullptr, &adapter->nv);
    }
    if (__atomic_exchange_n(&adapter->runtime.idlePokeFromInterrupt, false, __ATOMIC_ACQ_REL))
        nvrm_kpi_runtime_poke_idle(adapter);
}

void NVRMOpen::rcTimerHandler(OSObject *owner, IOTimerEventSource *sender) {
    auto *self = OSDynamicCast(NVRMOpen, owner);
    if (self == nullptr ||
        self->_adapter == nullptr ||
        !__atomic_load_n(&self->_adapter->rmAdapterInit, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (__atomic_load_n(&self->_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return;
    }
    rm_run_rc_callback(nullptr, &self->_adapter->nv);
    if (self->_adapter->nv.rc_timer_enabled && sender != nullptr) {
        sender->setTimeout(1, kSecondScale);
    }
}

bool NVRMOpen::bringupGspRm() {
    if (!rm_init_event_locks(nullptr, &_adapter->nv)) {
        NVRM_LOG("rm_init_event_locks() failed");
        return false;
    }
    _adapter->rmEventLocksInit = true;

    if (!rm_init_private_state(nullptr, &_adapter->nv)) {
        NVRM_LOG("rm_init_private_state() failed");
        return false;
    }
    _adapter->rmPrivateInit = true;

    NVRMOpenRegistry::initRuntimePower(_adapter);
    __atomic_store_n(&_adapter->optimusOwner, current_thread(), __ATOMIC_RELEASE);
    const auto initialized = rm_init_adapter(nullptr, &_adapter->nv);
    __atomic_store_n(&_adapter->optimusOwner, nullptr, __ATOMIC_RELEASE);
    if (!initialized) {
        NVRM_LOG("rm_init_adapter() failed");
        if ((_adapter->nv.flags & NV_FLAG_TRIGGER_FLR) != 0U) {
            NVRMOpenRegistry::disableInterrupts(_adapter);
            nv_trigger_gpu_flr(&_adapter->nv);
            _adapter->nv.flags &= ~NV_FLAG_TRIGGER_FLR;
            if (_adapter->flrFailed)
                NVRMOpenRegistry::quarantine(_adapter, "PCIe FLR failed after RM initialization failure");
        }
        return false;
    }
    (void)rm_get_gpu_uuid_raw(nullptr, &_adapter->nv);
    __atomic_store_n(&_adapter->rmAdapterInit, true, __ATOMIC_RELEASE);
    if (_adapter->nv.rc_timer_enabled)
        _adapter->rcTimer->setTimeout(1, kSecondScale);
    _adapter->nv.flags |= NV_FLAG_INITIALIZED;
    _adapter->info.gspRmActive = 1;

    if (!NVRMOpenRegistry::rmClientInit(_adapter)) {
        NVRM_LOG("RMAPI kernel client initialization failed");
        return false;
    }
    return true;
}

void NVRMOpen::teardownGspRm() {
    if (_adapter != nullptr) {
        if (_adapter->runtime.timer) {
            rm_cleanup_dynamic_power_management(nullptr, &_adapter->nv);
            thread_call_free(_adapter->runtime.timer);
            _adapter->runtime.timer = nullptr;
        }
        if (_adapter->rmPrivateInit) {
            rm_free_private_state(nullptr, &_adapter->nv);
            _adapter->rmPrivateInit = false;
        }
        if (_adapter->rmEventLocksInit) {
            rm_destroy_event_locks(nullptr, &_adapter->nv);
            _adapter->rmEventLocksInit = false;
        }
        _adapter->nv.queue = nullptr;
        NVRMOpenRegistry::freeWorkQueue(_adapter->workQueue);
        _adapter->workQueue = nullptr;
    }
    if (_rmGlobalRef) {
        NVRMOpenRegistry::releaseGlobalRm();
        _rmGlobalRef = false;
    }
}

void NVRMOpen::nvkmsEventCallback(const struct NvKmsKapiEvent *event) {
    if (event == nullptr || event->privateData == nullptr) {
        return;
    }
    auto *self = static_cast<NVRMOpen *>(event->privateData);
    auto *adapter = self->_adapter;
    NVNvkmsDeviceRef dev(adapter);
    if (!dev.get() || dev.get() != event->device) {
        return;
    }
    if (event->type == NVKMS_EVENT_TYPE_FLIP_OCCURRED) {
        const uint32_t headIdx = event->u.flipOccurred.head;
        const uint32_t layerIdx = event->u.flipOccurred.layer;
        if (headIdx >= NVKMS_KAPI_MAX_HEADS || layerIdx >= NVRM_DISPLAY_MAX_FLIP_LAYERS) {
            return;
        }
        NVRMHeadDisplayState &head = adapter->heads[headIdx];
        const uint64_t attempt = __atomic_load_n(&head.flip.attempt, __ATOMIC_ACQUIRE);
        NVRMDisplaySurfaceHandle *retired[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
        uint64_t completed = 0;
        bool pending = false;
        {
            // KAPI dispatches on the event worker, outside kmsLock. Wait for the submit reply before retiring.
            NVScopedLock guard(adapter->displayFlipLock);
            if (!adapter->flipEventsEnabled ||
                !NVRMOpenRegistry::currentNvkmsFlip(dev.get(), headIdx) ||
                !head.flip.occurred(layerIdx, attempt)) {
                return;
            }
            completed = head.flip.submitted;
            head.takeRetiredLayers(retired);
            head.retireCursorFlip();
            // Leave the primary available to the pipe. Its next flip can carry any interlocked update.
            if (head.hasPendingUpdates() && !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
                const auto rc = NVRMOpenRegistry::nvkmsCommitAuxLocked(adapter, headIdx, dev.get(), false);
                pending = rc == kIOReturnSuccess && head.hasPendingUpdates();
            }
        }
        for (auto *surf : retired) {
            if (surf != nullptr) {
                NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(adapter, surf);
            }
        }
        NVRMOpenRegistry::nvkmsNotifyHeadEvent(adapter, headIdx, NVRM_DISPLAY_EVENT_FLIP_OCCURRED, completed);
        if (pending) {
            NVScopedLock guard(adapter->displayFlipLock);
            if (adapter->flipEventsEnabled &&
                !head.flip.busy() &&
                !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
                const IOReturn rc = NVRMOpenRegistry::nvkmsCommitAuxLocked(adapter, headIdx, dev.get());
                if (rc != kIOReturnSuccess) {
                    NVRM_DBG("head[%u] deferred color/cursor update failed: 0x%x", headIdx, rc);
                }
            }
        }
        return;
    }

    NvKmsKapiDisplay changed = 0;
    if (event->type == NVKMS_EVENT_TYPE_DPY_CHANGED) {
        changed = event->u.displayChanged.display;
    } else if (event->type == NVKMS_EVENT_TYPE_DYNAMIC_DPY_CONNECTED) {
        changed = event->u.dynamicDisplayConnected.display;
    } else {
        return;
    }
    NVRM_DBG("NVKMS event %u for display 0x%x", static_cast<unsigned>(event->type), changed);
    if (!__atomic_load_n(&adapter->numHeads, __ATOMIC_ACQUIRE)) {
        self->startDisplayClients(false);
    }
    NVDADisplayFramebuffer::refreshDisplays(adapter, changed);
}

void NVRMOpen::populateConnectorTopology() {
    if (_adapter == nullptr ||
        !__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
        _adapter->nvkmsKapiDevice == nullptr ||
        _adapter->nvkmsResInfo == nullptr) {
        return;
    }
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;
    const struct NvKmsKapiDeviceResourcesInfo *res = _adapter->nvkmsResInfo;

    _adapter->connectorCount = 0;
    _adapter->physicalPortCount = 0;
    memset(_adapter->connectors, 0, sizeof(_adapter->connectors));
    memset(_adapter->physicalPorts, 0, sizeof(_adapter->physicalPorts));

    if (kapi.getConnectorInfo == nullptr) {
        return;
    }

    const bool hdmi20 = NVRMOpenRegistry::rmDisplayHdmi20(_adapter);
    const uint32_t totalConn =
        (res->numConnectors <= NVKMS_KAPI_MAX_CONNECTORS) ? res->numConnectors : NVKMS_KAPI_MAX_CONNECTORS;
    for (uint32_t i = 0; i < totalConn; ++i) {
        struct NvKmsKapiConnectorInfo ci {};
        if (!kapi.getConnectorInfo(dev, res->connectorHandles[i], &ci) &&
            !kapi.getConnectorInfo(dev, res->connectorHandles[i], &ci)) {
            NVRM_LOG("Unable to identify display connector 0x%x after retry", res->connectorHandles[i]);
            continue;
        }
        NVRMConnectorEntry &ce = _adapter->connectors[_adapter->connectorCount++];
        ce.handle = ci.handle;
        ce.type = ci.type;
        ce.physicalIndex = ci.physicalIndex;
        ce.signalFormat = ci.signalFormat;
        ce.numIncompatible = (ci.numIncompatibleConnectors <= NVKMS_KAPI_MAX_CONNECTORS) ? ci.numIncompatibleConnectors
                                                                                         : NVKMS_KAPI_MAX_CONNECTORS;
        for (uint32_t k = 0; k < ce.numIncompatible; ++k) {
            ce.incompatibleHandles[k] = ci.incompatibleConnectorHandles[k];
        }

        // Group dual-mode DP++ connectors sharing the same physicalIndex into a single 1-based physical port.
        NVRMPhysicalPortEntry *port = nullptr;
        for (uint32_t p = 0; p < _adapter->physicalPortCount; ++p) {
            if (_adapter->physicalPorts[p].physicalIndex == ci.physicalIndex) {
                port = &_adapter->physicalPorts[p];
                break;
            }
        }
        if (port == nullptr && _adapter->physicalPortCount < NVKMS_KAPI_MAX_CONNECTORS) {
            port = &_adapter->physicalPorts[_adapter->physicalPortCount++];
            port->portId = _adapter->physicalPortCount;
            port->physicalIndex = ci.physicalIndex;
        }
        if (port != nullptr) {
            ce.portId = port->portId;
            port->hdmi6G |= hdmi20 && ce.type == NVKMS_CONNECTOR_TYPE_HDMI;
            NVRM_DBG("port[%u] physical=%u connector=%u type=%s signal=%u",
                     ce.portId,
                     ce.physicalIndex,
                     ce.handle,
                     NvKmsConnectorTypeString(ce.type),
                     static_cast<unsigned>(ce.signalFormat));
            if (ci.signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP) {
                port->hasDp = true;
            } else {
                port->hasNonDp = true;
            }
        }
    }
}

bool NVRMOpen::bringupNvkmsAndDisplay() {
    // IOFramebuffer always maps its system aperture WC. Keep compute available without a UC alias.
    if (!NVRMOpenRegistry::displayWriteCombineAllowed()) {
        NVRM_LOG("RM disabled write combining, leaving the console in place");
        return false;
    }
    uint32_t hwHeadCount = 0;

    NVScopedLock pmGuard(NVRMOpenRegistry::pmTransitionLock);
    if (NVRMOpenRegistry::gNvkmsSuspended) {
        return false;
    }
    if (NVRMOpenRegistry::retainGlobalNvkms()) {
        _nvkmsRef = true;
        memset(&_adapter->nvkmsKapiTable, 0, sizeof(_adapter->nvkmsKapiTable));
        _adapter->nvkmsKapiTable.versionString = "";
        // A version mismatch returns the linked NVKMS version for the second call.
        NvBool kapiOk = nvKmsKapiGetFunctionsTableInternal(&_adapter->nvkmsKapiTable);
        if (!kapiOk && _adapter->nvkmsKapiTable.versionString != nullptr) {
            kapiOk = nvKmsKapiGetFunctionsTableInternal(&_adapter->nvkmsKapiTable);
        }
        if (kapiOk) {
            struct NvKmsKapiAllocateDeviceParams devParams {};
            devParams.gpuId = _adapter->nv.gpu_id;
            devParams.privateData = this;
            devParams.eventCallback = &NVRMOpen::nvkmsEventCallback;
            _adapter->nvkmsKapiDevice = _adapter->nvkmsKapiTable.allocateDevice(&devParams);
            NVRMOpenRegistry::markNvkmsDeviceReady(_adapter);

            if (__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE)) {
                const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
                struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;

                if (kapi.grabOwnership != nullptr && kapi.grabOwnership(dev)) {
                    _adapter->nvkmsOwnerHeld = true;
                }
                auto *resources = static_cast<struct NvKmsKapiDeviceResourcesInfo *>(
                    IOMallocZero(sizeof(struct NvKmsKapiDeviceResourcesInfo)));
                _adapter->displayFlipScratch =
                    static_cast<NVRMDisplayFlipScratch *>(IOMallocZero(sizeof(NVRMDisplayFlipScratch)));
                if (_adapter->nvkmsOwnerHeld &&
                    _adapter->displayFlipScratch &&
                    resources != nullptr &&
                    kapi.getDeviceResourcesInfo != nullptr &&
                    kapi.getDeviceResourcesInfo(dev, resources)) {
                    // Only a successful query can establish that this GPU has no display heads.
                    _adapter->nvkmsResInfo = resources;
                    const NvU32 n = resources->numHeads;
                    NVRM_DBG("Display resources: heads=%u cursor=%u ilut=%u olut=%u",
                             n,
                             resources->caps.maxCursorSizeInPixels,
                             resources->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.lutEntries,
                             resources->lutCaps.olut.lutEntries);
                    hwHeadCount = (n <= NVKMS_KAPI_MAX_HEADS) ? n : NVKMS_KAPI_MAX_HEADS;
                    _adapter->info.displayCapability = hwHeadCount ? NVRM_DISPLAY_CAPABLE : NVRM_DISPLAYLESS;
                } else if (resources) {
                    IOFree(resources, sizeof(*resources));
                }
            }
        }
    }

    if (hwHeadCount) {
        populateConnectorTopology();
        if (!NVRMOpenRegistry::nvkmsAllocQueryClient(_adapter)) {
            NVRM_LOG("NVKMS device query failed, disabling unverified VRAM scanout imports");
        }
    }
    __atomic_store_n(&_adapter->numHwHeads, hwHeadCount, __ATOMIC_RELEASE);
    NVRMOpenRegistry::probeRuntimePower(_adapter);

    if (hwHeadCount > 0 &&
        __atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) &&
        _adapter->nvkmsKapiDevice != nullptr &&
        _adapter->nvkmsKapiTable.declareEventInterest != nullptr) {
        const NvU32 mask = (1U << NVKMS_EVENT_TYPE_DPY_CHANGED) |
                           (1U << NVKMS_EVENT_TYPE_DYNAMIC_DPY_CONNECTED) |
                           (1U << NVKMS_EVENT_TYPE_DYNAMIC_DPY_DISCONNECTED) |
                           (1U << NVKMS_EVENT_TYPE_FLIP_OCCURRED);
        const bool enabled = _adapter->nvkmsKapiTable.declareEventInterest(_adapter->nvkmsKapiDevice, mask);
        NVScopedLock guard(_adapter->displayFlipLock);
        _adapter->flipEventsEnabled = enabled;
    }

    NVNvkmsDeviceRef dev(_adapter);
    pmGuard.unlock();
    startDisplayClients(true);
    return _adapter->info.displayCapability != NVRM_DISPLAY_QUERY_FAILED;
}

void NVRMOpen::startDisplayClients(bool initial) {
    NVScopedLock guard(_displayStartLock);
    const uint32_t hwHeadCount = __atomic_load_n(&_adapter->numHwHeads, __ATOMIC_ACQUIRE);
    const bool displayOnly = __atomic_load_n(&_adapter->displayOnly, __ATOMIC_ACQUIRE);
    if (_adapter->numHeads ||
        (!hwHeadCount && (!initial || displayOnly)) ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return;
    }

    // CGL and OpenCL need an offline framebuffer for renderer discovery even without a hardware head.
    const uint32_t headCount = hwHeadCount ? hwHeadCount : 1U;
    NVDADisplayFramebuffer *heads[NVKMS_KAPI_MAX_HEADS] {};
    for (uint32_t h = 0; h < headCount; ++h)
        heads[h] = NVDADisplayFramebuffer::withAdapter(_adapter, h);
    NVDADisplayFramebuffer::prepareDisplays(_adapter, heads);
    for (uint32_t h = 0; h < headCount; ++h) {
        auto *fb = heads[h];
        if (!fb)
            continue;
        if (fb->attach(this)) {
            // IOFramebuffer can match a display pipe during start.
            {
                NVScopedLock topologyGuard(_adapter->displayTopologyLock);
                __atomic_store_n(&_adapter->heads[h].framebuffer, fb, __ATOMIC_RELEASE);
            }
            if (fb->start(this)) {
                NVScopedLock topologyGuard(_adapter->displayTopologyLock);
                _framebuffers[_fbCount++] = fb;
                const bool demote = !displayOnly && _adapter->displayOnly;
                topologyGuard.unlock();
                if (demote)
                    fb->disableAcceleration();
#ifdef DEBUG
                NVRMOpenRegistry::publishDisplayMask(_adapter, h, fb->isDisplayConnected());
#endif
                continue;
            }
            {
                NVScopedLock topologyGuard(_adapter->displayTopologyLock);
                __atomic_store_n(
                    &_adapter->heads[h].framebuffer, static_cast<NVDADisplayFramebuffer *>(nullptr), __ATOMIC_RELEASE);
            }
            fb->detach(this);
        }
        NVRMOpenRegistry::nvkmsResetBacklight(_adapter, h);
        {
            NVScopedLock topologyGuard(_adapter->displayTopologyLock);
            _adapter->bindings[h] = NVRMDisplayBinding {};
        }
        fb->release();
    }
    if (!_fbCount) {
        return;
    }
    __atomic_store_n(&_adapter->numHeads, headCount, __ATOMIC_RELEASE);
    if (_fbCount < headCount)
        NVDADisplayFramebuffer::refreshDisplays(_adapter, 0);
    if (hwHeadCount > 0 && _adapter->physicalPortCount && _fbCount == headCount && _pciDevice != nullptr) {
        NVDC *agdc = NVDC::withAdapter(_adapter);
        if (agdc != nullptr) {
            // Suppress AppleGraphicsDevicePolicy before AppleGraphicsDeviceControl::start().
            agdc->setProperty("NeedsPolicyDriver", kOSBooleanFalse);
            if (agdc->attach(_pciDevice)) {
                if (agdc->start(_pciDevice)) {
                    _agdcService = agdc;
                    agdc->registerService();
                } else {
                    agdc->detach(_pciDevice);
                    agdc->release();
                }
            } else {
                agdc->release();
            }
        }
    }
}

void NVRMOpen::stopDisplayClients() {
    NVRMOpenRegistry::stopDisplayEvents(_adapter);
    NVScopedLock guard(_displayStartLock);

    if (_agdcService != nullptr) {
        if (_pciDevice != nullptr) {
            _agdcService->stop(_pciDevice);
            _agdcService->detach(_pciDevice);
        }
        OSSafeReleaseNULL(_agdcService);
    }

    // Stop framebuffers while head counts and state remain valid so each active NVKMS head shuts down.
    for (uint32_t i = 0; i < _fbCount; ++i) {
        if (_framebuffers[i] != nullptr) {
            _framebuffers[i]->stop(this);
            _framebuffers[i]->detach(this);
        }
    }

    if (_adapter != nullptr) {
        NVScopedLock topologyGuard(_adapter->displayTopologyLock);
        for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
            __atomic_store_n(
                &_adapter->heads[h].framebuffer, static_cast<NVDADisplayFramebuffer *>(nullptr), __ATOMIC_RELEASE);
        }
        __atomic_store_n(&_adapter->numHeads, 0U, __ATOMIC_RELEASE);
        __atomic_store_n(&_adapter->numHwHeads, 0U, __ATOMIC_RELEASE);
    }

    for (uint32_t i = 0; i < _fbCount; ++i) {
        OSSafeReleaseNULL(_framebuffers[i]);
    }
    _fbCount = 0;
}

void NVRMOpen::publishGpuRegistryProperties() {
    // OpenFirmware/Darwin PCI display contract requires model, VRAM,totalsize, and rom-revision as OSData.
    if (OSData *modelData = OSData::withBytes(_adapter->info.chipName,
                                              static_cast<unsigned int>(strlen(_adapter->info.chipName) + 1U))) {
        _pciDevice->setProperty("model", modelData);
        modelData->release();
    }
    const uint64_t vramBytes = _adapter->info.vramSizeBytes;
    if (OSData *vramData = OSData::withBytes(&vramBytes, sizeof(vramBytes))) {
        _pciDevice->setProperty("VRAM,totalsize", vramData);
        vramData->release();
    }
    if (_adapter->vbiosVersion[0] != '\0') {
        if (OSData *romData = OSData::withBytes(_adapter->vbiosVersion,
                                                static_cast<unsigned int>(strlen(_adapter->vbiosVersion) + 1U))) {
            _pciDevice->setProperty("rom-revision", romData);
            romData->release();
        }
    }
    _pciDevice->setProperty("VRAM,totalMB", static_cast<uint64_t>(vramBytes >> 20), 32);
    if (_adapter->tpcCount > 0) {
        _pciDevice->setProperty("NVTPCCount", static_cast<uint64_t>(_adapter->tpcCount), 32);
    }
    _pciDevice->setProperty("NVRuntimePower", _adapter->info.runtimePower ? kOSBooleanTrue : kOSBooleanFalse);
    _pciDevice->setProperty("NVBar1StaticBytes", _adapter->bar1StaticBytes, 64);
    _pciDevice->setProperty("NVRMArch", static_cast<uint64_t>(_adapter->info.arch), 32);
    _pciDevice->setProperty("NVRMSMVersion", static_cast<uint64_t>(_adapter->info.smVersion), 32);
    _pciDevice->setProperty("NVRMGspActive", _adapter->info.gspRmActive ? kOSBooleanTrue : kOSBooleanFalse);
}
