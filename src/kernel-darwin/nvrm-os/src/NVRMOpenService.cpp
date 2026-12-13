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
#include <kern/thread.h>
#include <kern/sched_prim.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMessage.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/acpi/IOACPIPlatformDevice.h>
#include <pexpert/pexpert.h>

#include "NVRMOpen/NVRMOpenService.hpp"
#include "NVRMOpen/NVDisplayFramebuffer.hpp"
#include "NVRMOpen/NVAGDC.hpp"

extern "C" NV_STATUS nvrm_pmgr_configure_tgp(nv_state_t *nv, NvU8 enable);

static void bar1Resize(IOPCIDevice *gpu);
static void bar1Reapply(IOPCIDevice *gpu);
static void bar1RestoreFirmware(IOPCIDevice *gpu);

namespace NVRMOpenRegistry {

#ifdef DEBUG
bool gDebugLogging = false;
#endif

static IOLock *gRegistryLock = nullptr;
static IOLock *gKernelMapLock = nullptr;
static IOLock *gNvkmsLock = nullptr;
static NVRMOpenAdapter *gAdapters[kNVRMMaxAdapters] {};
static nv_state_t gControlState {};
static uint32_t gRmRefCount = 0;
static uint32_t gNvkmsRefCount = 0;
static bool gInitialized = false;
static volatile SInt32 gPowerStateBits = 1; // bit 0: AC plugged (default 1), bit 1: battery present, bit 2: probed

static bool readPowerSourceProperties(IOService *ps, bool *outAcPlugged, bool *outBatteryPresent) {
    if (ps == nullptr) {
        return false;
    }
    bool batteryPresent = false;
    bool acPlugged = true;

    OSObject *battObj = ps->copyProperty("BatteryInstalled");
    if (OSBoolean *battBool = OSDynamicCast(OSBoolean, battObj)) {
        batteryPresent = battBool->getValue();
    }
    OSSafeReleaseNULL(battObj);

    if (batteryPresent) {
        OSObject *extObj = ps->copyProperty("ExternalConnected");
        if (OSBoolean *extBool = OSDynamicCast(OSBoolean, extObj)) {
            acPlugged = extBool->getValue();
        }
        OSSafeReleaseNULL(extObj);
    }

    if (outAcPlugged != nullptr) {
        *outAcPlugged = acPlugged;
    }
    if (outBatteryPresent != nullptr) {
        *outBatteryPresent = batteryPresent;
    }
    return true;
}

bool updatePowerSourceCache(bool acPlugged, bool batteryPresent) {
    const SInt32 bits = (acPlugged ? 1 : 0) | (batteryPresent ? 2 : 0) | 4;
    const SInt32 prev = __atomic_exchange_n(&gPowerStateBits, bits, __ATOMIC_ACQ_REL);
    return (prev != bits);
}

void queryPowerSource(bool *outAcPlugged, bool *outBatteryPresent, bool forceRefresh) {
    SInt32 bits = __atomic_load_n(&gPowerStateBits, __ATOMIC_ACQUIRE);
    if (forceRefresh || (bits & 4) == 0) {
        bool acPlugged = true;
        bool batteryPresent = false;
        if (OSDictionary *matching = IOService::serviceMatching("IOPMPowerSource")) {
            IOService *ps = IOService::copyMatchingService(matching);
            matching->release();
            if (ps != nullptr) {
                readPowerSourceProperties(ps, &acPlugged, &batteryPresent);
                ps->release();
                (void)updatePowerSourceCache(acPlugged, batteryPresent);
                bits = __atomic_load_n(&gPowerStateBits, __ATOMIC_ACQUIRE);
            }
        }
    }
    if (outAcPlugged != nullptr) {
        *outAcPlugged = ((bits & 1) != 0);
    }
    if (outBatteryPresent != nullptr) {
        *outBatteryPresent = ((bits & 2) != 0);
    }
}

void syncNotebookTgp(NVRMOpenAdapter *adapter, bool acPlugged, bool batteryPresent, bool force) {
    if (adapter == nullptr ||
        !adapter->tgpBootEnabled ||
        !batteryPresent ||
        !adapter->rmAdapterInit ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return;
    }
    const int8_t want = acPlugged ? 1 : 0;
    if (!force && adapter->tgpAppliedState == want) {
        return;
    }
    if (!force && want == 1 && adapter->tgpFailCount >= 5U) {
        return;
    }
    const NV_STATUS st = nvrm_pmgr_configure_tgp(&adapter->nv, static_cast<NvU8>(want));
    if (st == NV_OK) {
        adapter->tgpAppliedState = want;
        adapter->tgpFailCount = 0;
        if (adapter->pciDevice != nullptr) {
            adapter->pciDevice->setProperty("NVTgpModeActive", want ? kOSBooleanTrue : kOSBooleanFalse);
        }
        NVRM_LOG("Notebook TGP mode %s (nvrmtgp=1)", want ? "enabled" : "reset");
    } else {
        if (adapter->tgpFailCount < 5U) {
            adapter->tgpFailCount++;
        }
        NVRM_LOG("Notebook TGP mode %s failed (status=0x%x)", want ? "enable" : "reset", st);
    }
}

bool initialize() {
    if (gInitialized) {
        return true;
    }
    gRegistryLock = IOLockAlloc();
    gKernelMapLock = IOLockAlloc();
    gNvkmsLock = IOLockAlloc();
    if (gRegistryLock == nullptr || gKernelMapLock == nullptr || gNvkmsLock == nullptr) {
        if (gNvkmsLock != nullptr) {
            IOLockFree(gNvkmsLock);
            gNvkmsLock = nullptr;
        }
        if (gKernelMapLock != nullptr) {
            IOLockFree(gKernelMapLock);
            gKernelMapLock = nullptr;
        }
        if (gRegistryLock != nullptr) {
            IOLockFree(gRegistryLock);
            gRegistryLock = nullptr;
        }
        return false;
    }
    memset(gAdapters, 0, sizeof(gAdapters));
    memset(&gControlState, 0, sizeof(gControlState));
    gControlState.flags = NV_FLAG_CONTROL;

    initKernelKapiCopyin();
#ifdef DEBUG
    int dbgFlag = 0;
    gDebugLogging = PE_parse_boot_argn("-nvrmdbg", &dbgFlag, sizeof(dbgFlag));
#endif
    gInitialized = true;
    return true;
}

void shutdown() {
    if (!gInitialized) {
        return;
    }
    shutdownKernelKapiCopyin();
    if (gNvkmsLock != nullptr) {
        IOLockFree(gNvkmsLock);
        gNvkmsLock = nullptr;
    }
    if (gKernelMapLock != nullptr) {
        IOLockFree(gKernelMapLock);
        gKernelMapLock = nullptr;
    }
    if (gRegistryLock != nullptr) {
        IOLockFree(gRegistryLock);
        gRegistryLock = nullptr;
    }
    gInitialized = false;
}

bool retainGlobalRm() {
    if (!initialize()) {
        return false;
    }
    NVScopedLock guard(gRegistryLock);
    bool ok = true;
    if (gRmRefCount == 0) {
        ok = (rm_init_rm(nullptr) != NV_FALSE);
        // Export cleanup walks the control device's event list even for adapter-owned memory.
        if (ok && !rm_init_event_locks(nullptr, &gControlState)) {
            gControlState.event_spinlock = nullptr;
            rm_shutdown_rm(nullptr);
            ok = false;
        }
    }
    if (ok) {
        gRmRefCount++;
    }
    return ok;
}

void releaseGlobalRm() {
    if (!gRegistryLock) {
        return;
    }
    NVScopedLock guard(gRegistryLock);
    if (gRmRefCount > 0) {
        gRmRefCount--;
        if (gRmRefCount == 0) {
            rm_destroy_event_locks(nullptr, &gControlState);
            gControlState.event_spinlock = nullptr;
            rm_shutdown_rm(nullptr);
        }
    }
}

bool retainGlobalNvkms() {
    if (!initialize()) {
        return false;
    }
    NVScopedLock guard(gRegistryLock);
    bool ok = true;
    if (gNvkmsRefCount == 0) {
        ok = (nvKmsModuleLoad() != NV_FALSE);
    }
    if (ok) {
        gNvkmsRefCount++;
    }
    return ok;
}

void releaseGlobalNvkms() {
    if (!gRegistryLock) {
        return;
    }
    NVScopedLock guard(gRegistryLock);
    if (gNvkmsRefCount > 0) {
        gNvkmsRefCount--;
        if (gNvkmsRefCount == 0) {
            nvKmsModuleUnload();
        }
    }
}

IOLock *getKernelMapLock() { return gKernelMapLock; }

IOLock *getNvkmsLock() { return gNvkmsLock; }

struct NvKmsKapiDevice *retainNvkmsDeviceLocked(NVRMOpenAdapter *adapter) {
    if (adapter->nvkmsKapiReady && !adapter->nvkmsKapiDraining && adapter->nvkmsKapiDevice != nullptr) {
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

void drainNvkmsDevice(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || adapter->nvkmsDeviceLock == nullptr) {
        return;
    }
    IOInterruptState s = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    adapter->nvkmsKapiDraining = true;
    adapter->nvkmsKapiReady = false;
    while (adapter->nvkmsKapiRefCount) {
        assert_wait(&adapter->nvkmsKapiRefCount, THREAD_UNINT);
        IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, s);
        thread_block(THREAD_CONTINUE_NULL);
        s = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, s);
}

static void markNvkmsDeviceReady(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return;
    }
    if (adapter->nvkmsDeviceLock != nullptr) {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
        if (adapter->nvkmsKapiDevice != nullptr) {
            adapter->nvkmsKapiRefCount = 0U;
            adapter->nvkmsKapiDraining = false;
            adapter->nvkmsKapiReady = true;
        } else {
            adapter->nvkmsKapiReady = false;
        }
        IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, s);
    } else if (adapter->nvkmsKapiDevice != nullptr) {
        adapter->nvkmsKapiRefCount = 0U;
        adapter->nvkmsKapiDraining = false;
        adapter->nvkmsKapiReady = true;
    } else {
        adapter->nvkmsKapiReady = false;
    }
    drainDeferredSurfaces(adapter, adapter->nvkmsKapiDevice);
}

static bool hasNvkmsDevice(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return false;
    }
    if (adapter->nvkmsDeviceLock == nullptr) {
        return adapter->nvkmsKapiDevice != nullptr;
    }
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    const bool present = (adapter->nvkmsKapiDevice != nullptr);
    IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, s);
    return present;
}

bool registerAdapter(NVRMOpenAdapter *adapter) {
    if (!initialize() || !adapter) {
        return false;
    }
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        if (!gAdapters[i]) {
            adapter->info.gpuIndex = i;
            gAdapters[i] = adapter;
            return true;
        }
    }
    return false;
}

void unregisterAdapter(NVRMOpenAdapter *adapter) {
    if (!gRegistryLock || !adapter) {
        return;
    }
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        if (gAdapters[i] == adapter) {
            gAdapters[i] = nullptr;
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
            if (!a || !a->pciDevice) {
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

    // Resolve upstream PCIe root ports, bridges, and host-bridge sibling functions (e.g. 00:00.0 FHB).
    for (uint32_t i = 0; i < rootCount; ++i) {
        for (IORegistryEntry *cur = roots[i]->getParentEntry(gIOServicePlane); cur;
             cur = cur->getParentEntry(gIOServicePlane)) {
            IOPCIDevice *bridge = OSDynamicCast(IOPCIDevice, cur);
            if (bridge &&
                bridge->getBusNumber() == bus &&
                bridge->getDeviceNumber() == dev &&
                bridge->getFunctionNumber() == func) {
                return bridge;
            }
            if (OSIterator *it = cur->getChildIterator(gIOServicePlane)) {
                IOPCIDevice *found = nullptr;
                while (OSObject *obj = it->getNextObject()) {
                    if (IOPCIDevice *child = OSDynamicCast(IOPCIDevice, obj)) {
                        if (child->getBusNumber() == bus &&
                            child->getDeviceNumber() == dev &&
                            child->getFunctionNumber() == func) {
                            found = child;
                            break;
                        }
                    }
                }
                it->release();
                if (found != nullptr) {
                    return found;
                }
            }
        }
    }
    return nullptr;
}

bool adapterOwnsBootConsole(const NVRMOpenAdapter *adapter, PE_Video *outConsoleInfo) {
    // Only VGA/display-controller class (0x0300xx) can own UEFI GOP console; 3D controllers (0x0302xx) cannot.
    if (!adapter || adapter->pciSubClass != 0x00) {
        return false;
    }
    const uint64_t bar1 = adapter->nv.bars[NV_GPU_BAR_INDEX_FB].cpu_address;
    const uint64_t bar1Len = adapter->nv.bars[NV_GPU_BAR_INDEX_FB].size;
    const uint64_t bar2 = adapter->nv.bars[NV_GPU_BAR_INDEX_IMEM].cpu_address;
    const uint64_t bar2Len = adapter->nv.bars[NV_GPU_BAR_INDEX_IMEM].size;

    PE_Video info {};
    IOPlatformExpert *platform = IOService::getPlatform();
    if (!platform ||
        platform->getConsoleInfo(&info) != kIOReturnSuccess ||
        info.v_baseAddr == 0 ||
        info.v_width == 0 ||
        info.v_height == 0) {
        return false;
    }

    const uint64_t cBase = static_cast<uint64_t>(info.v_baseAddr);
    const bool inBar1 = bar1 != 0 && bar1Len != 0 && cBase >= bar1 && cBase < (bar1 + bar1Len);
    const bool inBar2 = bar2 != 0 && bar2Len >= 0x1000000ULL && cBase == (bar2 + 0x1000000ULL);
    if (!inBar1 && !inBar2) {
        return false;
    }
    if (outConsoleInfo) {
        *outConsoleInfo = info;
    }
    return true;
}

bool isBootConsoleHandedOff() {
    if (!gRegistryLock) {
        return false;
    }
    NVScopedLock guard(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        NVRMOpenAdapter *a = gAdapters[i];
        if (a != nullptr && (__atomic_load_n(&a->consoleDisabled, __ATOMIC_ACQUIRE) ||
                             __atomic_load_n(&a->nv.is_shutdown, __ATOMIC_ACQUIRE) != NV_FALSE)) {
            return true;
        }
    }
    return false;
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

// Prefer NV_PMC_BOOT_42 ([29:24] arch, [23:20] impl) with fallback to NV_PMC_BOOT_0; reject pre-Turing.
bool classifyTuringThroughBlackwell(uint32_t pmcBoot0,
                                    uint32_t pmcBoot42,
                                    uint16_t pciDeviceId,
                                    NVRMGpuArch *outArch,
                                    uint8_t *outSmVersion,
                                    NVRMGpuClassTable *outClasses,
                                    char *outChipName,
                                    size_t chipNameLen) {
    uint32_t archField = 0;
    uint32_t implField = 0;
    if (pmcBoot42 != 0 && pmcBoot42 != 0xFFFFFFFFU) {
        archField = (pmcBoot42 >> 24) & 0x3FU;
        implField = (pmcBoot42 >> 20) & 0x0FU;
    } else if (pmcBoot0 != 0 && pmcBoot0 != 0xFFFFFFFFU) {
        archField = (pmcBoot0 >> 24) & 0x1FU;
        implField = (pmcBoot0 >> 20) & 0x0FU;
    } else {
        return false;
    }

    NVRMGpuClassTable cls {};
    NVRMGpuArch arch;
    uint8_t sm;
    const char *familyStr;

    switch (archField) {
    case 0x16:
        arch = NVRM_ARCH_TURING;
        sm = 75;
        cls.clsGpfifo = 0xC46F;
        cls.clsUsermode = 0xC461;
        cls.clsEng3D = 0xC597;
        cls.clsCompute = 0xC5C0;
        cls.clsCopy = 0xC5B5;
        cls.clsDisplay = 0xC570;
        familyStr = "Turing";
        break;

    case 0x17:
        arch = NVRM_ARCH_AMPERE;
        sm = (implField == 0) ? 80 : 86;
        cls.clsGpfifo = 0xC56F;
        cls.clsUsermode = 0xC561;
        cls.clsEng3D = (implField == 0) ? 0xC697 : 0xC797;
        cls.clsCompute = (implField == 0) ? 0xC6C0 : 0xC7C0;
        cls.clsCopy = (implField == 0) ? 0xC6B5 : 0xC7B5;
        cls.clsDisplay = 0xC670;
        familyStr = "Ampere";
        break;

    case 0x19:
        arch = NVRM_ARCH_ADA;
        sm = 89;
        cls.clsGpfifo = 0xC56F;
        cls.clsUsermode = 0xC561;
        cls.clsEng3D = 0xC997;
        cls.clsCompute = 0xC9C0;
        cls.clsCopy = 0xC7B5;
        cls.clsDisplay = 0xC770;
        familyStr = "Ada Lovelace";
        break;

    case 0x1A:
        arch = NVRM_ARCH_BLACKWELL;
        sm = 100;
        cls.clsGpfifo = 0xC96F;
        cls.clsUsermode = 0xC661;
        cls.clsEng3D = 0xCD97;
        cls.clsCompute = 0xCDC0;
        cls.clsCopy = 0xC9B5;
        cls.clsDisplay = 0xCB70;
        familyStr = "Blackwell";
        break;

    case 0x1B:
        arch = NVRM_ARCH_BLACKWELL;
        sm = 120;
        cls.clsGpfifo = 0xCA6F;
        cls.clsUsermode = 0xC761;
        cls.clsEng3D = 0xCE97;
        cls.clsCompute = 0xCEC0;
        cls.clsCopy = 0xCAB5;
        cls.clsDisplay = 0xCB70;
        familyStr = "Blackwell";
        break;

    default:
        return false;
    }

    if (outArch)
        *outArch = arch;
    if (outSmVersion)
        *outSmVersion = sm;
    if (outClasses)
        *outClasses = cls;
    if (outChipName && chipNameLen > 0) {
        snprintf(outChipName, chipNameLen, "NVIDIA %s (0x%04X, SM%u)", familyStr, pciDeviceId, sm);
    }
    return true;
}

void notifyAdapterEvents(NVRMOpenAdapter *adapter, uint32_t engineMask) {
    if (adapter == nullptr || adapter->eventLock == nullptr) {
        return;
    }
    NVRMEventSlot snapshot[kNVRMMaxEventCallbacks] {};
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    memcpy(snapshot, adapter->eventSlots, sizeof(snapshot));
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);

    for (uint32_t i = 0; i < kNVRMMaxEventCallbacks; ++i) {
        if (snapshot[i].callback != nullptr) {
            snapshot[i].callback(snapshot[i].context, engineMask);
        }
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

static void unlockAndRestoreDisplayHeads(NVRMOpenAdapter *adapter, NVScopedLock &pmGuard) {
    NVDADisplayFramebuffer *fbs[NVKMS_KAPI_MAX_HEADS] {};
    uint32_t count = 0;
    if (adapter->nvkmsKapiReady) {
        for (uint32_t h = 0; h < adapter->numHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
            if (auto *fb = adapter->heads[h].framebuffer) {
                fb->retain();
                fbs[count++] = fb;
            }
        }
    }
    pmGuard.unlock();

    // NVKMS leaves owned heads inactive. Clear all assignments before reprobe to allow head swaps.
    for (uint32_t h = 0; h < count; ++h) {
        fbs[h]->clearTopologyAssignment();
    }
    for (uint32_t h = 0; h < count; ++h) {
        fbs[h]->handleSystemWake();
    }
    for (uint32_t h = 0; h < count; ++h) {
        fbs[h]->release();
    }
}

IOReturn suspendAdapter(NVRMOpenAdapter *adapter) {
    if (!adapter || !adapter->adapterLock || !adapter->pmTransitionLock) {
        return kIOReturnBadArgument;
    }
    NVScopedLock pmGuard(adapter->pmTransitionLock);
    {
        NVScopedLock adapterGuard(adapter->adapterLock);
        if (!adapter->rmAdapterInit ||
            adapter->suspended ||
            __atomic_load_n(&adapter->nv.is_shutdown, __ATOMIC_ACQUIRE) != NV_FALSE) {
            return kIOReturnSuccess;
        }
    }

    // Quiesce accelerator channels and paging ops BEFORE suspending NVKMS/GSP-RM, regardless of PM call order.
    NVRMPmHookFn preSuspend = nullptr;
    void *hookCtx = nullptr;
    {
        NVScopedLock hookGuard(adapter->pmHookLock);
        preSuspend = adapter->preSuspendHook;
        hookCtx = adapter->pmHookContext;
    }
    if (preSuspend) {
        preSuspend(hookCtx);
    }

    {
        NVScopedLock adapterGuard(adapter->adapterLock);
        __atomic_store_n(&adapter->suspended, true, __ATOMIC_RELEASE);
    }

    if (adapter->perfBoostCall != nullptr) {
        thread_call_cancel(adapter->perfBoostCall);
        for (uint32_t w = 0; w < 200U && __atomic_load_n(&adapter->perfBoostInFlight, __ATOMIC_ACQUIRE) != 0U; ++w) {
            IOSleep(1);
        }
    }

    // Drain any in-flight on-demand telemetry RPC before entering standby.
    {
        NVScopedLock telGuard(adapter->rmTelemetryLock);
        adapter->rmLiveTelemetryNs = 0;
    }

    bool priorDpmsOff[NVKMS_KAPI_MAX_HEADS] {};
    const bool hadNvkms = hasNvkmsDevice(adapter);
    if (hadNvkms) {
        drainNvkmsDevice(adapter);
        {
            NVScopedLock kmsGuard(getNvkmsLock());
            nvKmsSuspend(adapter->nv.gpu_id);
        }
        for (uint32_t h = 0; h < adapter->numHwHeads; ++h) {
            uint64_t seq = 0;
            {
                NVScopedLock flipGuard(adapter->displayFlipLock);
                NVRMHeadDisplayState &head = adapter->heads[h];
                head.flip.quiesce();
                head.modeActive = false;
                priorDpmsOff[h] = head.dpmsOff;
                head.dpmsOff = true;
                seq = head.flip.submitted;
            }
            nvkmsNotifyHeadEvent(adapter, h, NVRM_DISPLAY_EVENT_MODESET, seq);
        }
    }
    if (adapter->rcTimer) {
        adapter->rcTimer->cancelTimeout();
    }

    const NV_STATUS st = rm_power_management(nullptr, &adapter->nv, NV_PM_ACTION_STANDBY);
    if (st != NV_OK) {
        NVRM_LOG("suspendAdapter: rm_power_management(STANDBY) failed (0x%x)", st);
        if (adapter->nv.rc_timer_enabled && adapter->rcTimer) {
            adapter->rcTimer->setTimeoutMS(1000);
        }
        if (hadNvkms) {
            {
                NVScopedLock kmsGuard(getNvkmsLock());
                nvKmsResume(adapter->nv.gpu_id);
            }
            drainScanoutBackings(adapter, adapter->nvkmsKapiDevice, false);
            {
                NVScopedLock flipGuard(adapter->displayFlipLock);
                for (uint32_t h = 0; h < adapter->numHwHeads; ++h) {
                    adapter->heads[h].dpmsOff = priorDpmsOff[h];
                }
            }
            markNvkmsDeviceReady(adapter);
        }
        {
            NVScopedLock adapterGuard(adapter->adapterLock);
            __atomic_store_n(&adapter->suspended, false, __ATOMIC_RELEASE);
        }
        NVRMPmHookFn postResume = nullptr;
        {
            NVScopedLock hookGuard(adapter->pmHookLock);
            postResume = adapter->postResumeHook;
            hookCtx = adapter->pmHookContext;
        }
        if (postResume) {
            postResume(hookCtx);
        }
        unlockAndRestoreDisplayHeads(adapter, pmGuard);
        return kIOReturnIOError;
    }

    adapter->nv.flags |= NV_FLAG_SUSPENDED;
    // Disable interrupts only after standby RPCs finish draining on GSP-RM.
    for (uint32_t i = 0; i < adapter->intrCount; ++i) {
        if (adapter->intrSources[i]) {
            adapter->intrSources[i]->disable();
        }
    }
    NVRM_DBG("suspendAdapter: entered standby");
    return kIOReturnSuccess;
}

IOReturn resumeAdapter(NVRMOpenAdapter *adapter) {
    if (!adapter || !adapter->adapterLock || !adapter->pmTransitionLock) {
        return kIOReturnBadArgument;
    }

    {
        NVScopedLock pmGuard(adapter->pmTransitionLock);
        {
            NVScopedLock adapterGuard(adapter->adapterLock);
            if (!adapter->rmAdapterInit ||
                !adapter->suspended ||
                __atomic_load_n(&adapter->nv.is_shutdown, __ATOMIC_ACQUIRE) != NV_FALSE) {
                return kIOReturnSuccess;
            }
        }

        if (adapter->pciDevice) {
            adapter->pciDevice->setMemoryEnable(true);
            adapter->pciDevice->setBusMasterEnable(true);
            adapter->pciDevice->enablePCIPowerManagement(kPCIPMCSPowerStateD0);
        }
        // Re-enable interrupts before resume so GSP-RM boot/resume RPCs complete.
        for (uint32_t i = 0; i < adapter->intrCount; ++i) {
            if (adapter->intrSources[i]) {
                adapter->intrSources[i]->enable();
            }
        }

        const NV_STATUS st = rm_power_management(nullptr, &adapter->nv, NV_PM_ACTION_RESUME);
        if (st != NV_OK) {
            NVRM_LOG("resumeAdapter: rm_power_management(RESUME) failed (0x%x)", st);
            return kIOReturnIOError;
        }

        adapter->nv.flags &= ~NV_FLAG_SUSPENDED;
        {
            NVScopedLock mmapGuard(adapter->mmapLock);
            adapter->allMappingsRevoked = false;
            adapter->safeToMmap = true;
        }
        if (adapter->nv.rc_timer_enabled && adapter->rcTimer) {
            adapter->rcTimer->setTimeoutMS(1000);
        }
        if (hasNvkmsDevice(adapter)) {
            {
                NVScopedLock kmsGuard(getNvkmsLock());
                nvKmsResume(adapter->nv.gpu_id);
            }
            drainScanoutBackings(adapter, adapter->nvkmsKapiDevice, false);
            markNvkmsDeviceReady(adapter);
        }

        bool acPlugged = true;
        bool batteryPresent = false;
        queryPowerSource(&acPlugged, &batteryPresent, true);
        if (batteryPresent) {
            rm_power_source_change_event(nullptr, acPlugged ? 0U : 1U);
        }

        {
            NVScopedLock adapterGuard(adapter->adapterLock);
            __atomic_store_n(&adapter->suspended, false, __ATOMIC_RELEASE);
        }

        if (batteryPresent) {
            syncNotebookTgp(adapter, acPlugged, batteryPresent, true);
        }

        NVRMPmHookFn postResume = nullptr;
        void *hookCtx = nullptr;
        {
            NVScopedLock hookGuard(adapter->pmHookLock);
            postResume = adapter->postResumeHook;
            hookCtx = adapter->pmHookContext;
        }
        if (postResume) {
            postResume(hookCtx);
        }

        unlockAndRestoreDisplayHeads(adapter, pmGuard);
    }
    return kIOReturnSuccess;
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
        if (adapter->nvkmsKapiTable.declareEventInterest) {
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

static void teardownNvkmsDevice(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return;
    }

    stopDisplayEvents(adapter);
    drainNvkmsDevice(adapter);

    auto *dev = adapter->nvkmsKapiDevice;
    if (dev == nullptr) {
        drainScanoutBackings(adapter, nullptr, true);
        return;
    }
    if (adapter->displayTopologyLock != nullptr) {
        NVScopedLock topoGuard(adapter->displayTopologyLock);
    }
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    if (adapter->nvkmsOwnerHeld && kapi.releaseOwnership != nullptr) {
        kapi.releaseOwnership(dev);
        adapter->nvkmsOwnerHeld = false;
    }
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        uint64_t seq = 0;
        {
            NVScopedLock guard(adapter->displayFlipLock);
            auto &flip = adapter->heads[h].flip;
            flip.quiesce();
            seq = flip.submitted;
        }
        nvkmsNotifyHeadEvent(adapter, h, NVRM_DISPLAY_EVENT_MODESET, seq);
        nvkmsFreeHeadAuxSurfaces(adapter, h, dev);
        if (adapter->heads[h].scanoutSurf != nullptr && kapi.destroySurface != nullptr) {
            kapi.destroySurface(dev, adapter->heads[h].scanoutSurf);
            adapter->heads[h].scanoutSurf = nullptr;
        }
        OSSafeReleaseNULL(adapter->heads[h].scanoutRange);
        adapter->heads[h].modeActive = false;
    }

    if (adapter->nvkmsDeviceLock) {
        const auto state = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
        adapter->nvkmsKapiDevice = nullptr;
        IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, state);
    } else {
        adapter->nvkmsKapiDevice = nullptr;
    }
    adapter->nvkmsKapiReady = false;
    adapter->firstModesetCommitted = false;
    drainDeferredSurfaces(adapter, dev);
    drainScanoutBackings(adapter, dev, true);
    nvkmsFreeQueryClient(adapter);
    if (kapi.freeDevice != nullptr) {
        kapi.freeDevice(dev);
    }
}

static void shutdownGspRmCore(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return;
    }
    rmClientShutdown(adapter);
    if (adapter->rcTimer != nullptr) {
        adapter->rcTimer->cancelTimeout();
    }
    if (adapter->rmAdapterInit) {
        // Keep MSI interrupts active during rm_disable_adapter() so GSP-RM unload RPCs drain,
        // then disable interrupts before rm_shutdown_adapter() tears down BAR1/WPR2/GSP.
        rm_disable_adapter(nullptr, &adapter->nv);
        for (uint32_t i = 0; i < adapter->intrCount; ++i) {
            if (adapter->intrSources[i] != nullptr) {
                adapter->intrSources[i]->disable();
            }
        }
        rm_shutdown_adapter(nullptr, &adapter->nv);
        adapter->rmAdapterInit = false;
        adapter->info.gspRmActive = 0;
        adapter->nv.flags &= ~NV_FLAG_INITIALIZED;
    }
    if ((adapter->nv.flags & NV_FLAG_TRIGGER_FLR) != 0U) {
        nv_trigger_gpu_flr(&adapter->nv);
        adapter->nv.flags &= ~NV_FLAG_TRIGGER_FLR;
    }
}

void shutdownAdapter(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || adapter->adapterLock == nullptr || adapter->pmTransitionLock == nullptr) {
        return;
    }
    NVScopedLock pmGuard(adapter->pmTransitionLock);
    if (__atomic_load_n(&adapter->nv.is_shutdown, __ATOMIC_ACQUIRE) != NV_FALSE) {
        return;
    }

    const bool alreadySuspended = ((adapter->nv.flags & NV_FLAG_SUSPENDED) != 0U);
    if (alreadySuspended) {
        {
            NVScopedLock adapterGuard(adapter->adapterLock);
            __atomic_store_n(&adapter->suspended, true, __ATOMIC_RELEASE);
            __atomic_store_n(&adapter->nv.is_shutdown, NV_TRUE, __ATOMIC_RELEASE);
        }
        if (adapter->pciDevice != nullptr) {
            adapter->pciDevice->setBusMasterEnable(false);
            IODelay(1);
        }
        NVRM_DBG("shutdownAdapter: completed from standby");
        return;
    }

    NVRMPmHookFn preSuspend = nullptr;
    void *hookCtx = nullptr;
    {
        NVScopedLock hookGuard(adapter->pmHookLock);
        preSuspend = adapter->preSuspendHook;
        hookCtx = adapter->pmHookContext;
    }
    if (preSuspend != nullptr) {
        preSuspend(hookCtx);
    }

    {
        NVScopedLock adapterGuard(adapter->adapterLock);
        __atomic_store_n(&adapter->suspended, true, __ATOMIC_RELEASE);
        __atomic_store_n(&adapter->nv.is_shutdown, NV_TRUE, __ATOMIC_RELEASE);
    }

    if (adapter->rmTelemetryLock != nullptr) {
        NVScopedLock telGuard(adapter->rmTelemetryLock);
        adapter->rmLiveTelemetryNs = 0;
    }

    teardownNvkmsDevice(adapter);
    shutdownGspRmCore(adapter);

    if (adapter->pciDevice != nullptr) {
        adapter->pciDevice->setBusMasterEnable(false);
        IODelay(1);
    }
    NVRM_DBG("shutdownAdapter: GSP-RM and NVKMS teardown complete");
}

}

OSDefineMetaClassAndStructors(NVRMOpen, super);

static constexpr uint16_t kNVIDIAPciVendorId = 0x10DE;
static IOPMPowerState kNVRMOpenPowerStates[2] {
    {kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {kIOPMPowerStateVersion1, kIOPMPowerOn | kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0},
};

IOService *NVRMOpen::probe(IOService *provider, SInt32 *score) {
    int disableFlag = 0;
    if (PE_parse_boot_argn("-nvrmoff", &disableFlag, sizeof(disableFlag))) {
        return nullptr;
    }

    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
    if (pci == nullptr) {
        return nullptr;
    }

    const uint16_t vendorId = pci->configRead16(kIOPCIConfigVendorID);
    const uint8_t baseCls = pci->configRead8(kIOPCIConfigClassCode + 2);
    if (vendorId != kNVIDIAPciVendorId || baseCls != 0x03) {
        return nullptr;
    }

    if (score != nullptr) {
        *score = 60000;
    }
    return super::probe(provider, score);
}

bool NVRMOpen::start(IOService *provider) {
    if (!super::start(provider)) {
        return false;
    }
    if (!NVRMOpenRegistry::initialize()) {
        return false;
    }

    _pciDevice = OSDynamicCast(IOPCIDevice, provider);
    if (_pciDevice == nullptr) {
        return false;
    }
    _pciDevice->retain();

    if (!_pciDevice->open(this)) {
        NVRM_LOG("Failed to open IOPCIDevice provider");
        OSSafeReleaseNULL(_pciDevice);
        return false;
    }

    _pciDevice->setMemoryEnable(true);
    _pciDevice->setBusMasterEnable(true);
    _pciDevice->enablePCIPowerManagement(kPCIPMCSPowerStateD0);

    _adapter = static_cast<NVRMOpenAdapter *>(IOMallocZero(sizeof(NVRMOpenAdapter)));
    if (_adapter == nullptr) {
        teardown();
        return false;
    }

    _adapter->pciDevice = _pciDevice;
    _adapter->adapterLock = IOLockAlloc();
    _adapter->pmTransitionLock = IOLockAlloc();
    _adapter->pmHookLock = IOLockAlloc();
    _adapter->mmapLock = IOLockAlloc();
    _adapter->displayFlipLock = IOLockAlloc();
    _adapter->displayTopologyLock = IOLockAlloc();
    _adapter->rmTelemetryLock = IOLockAlloc();
    _adapter->eventLock = IOSimpleLockAlloc();
    _adapter->nvkmsDeviceLock = IOSimpleLockAlloc();
    _adapter->workLoop = IOWorkLoop::workLoop();
    _adapter->workQueue = NVRMOpenRegistry::allocWorkQueue();
    _adapter->safeToMmap = true;
    int tgpArg = 0;
    _adapter->tgpBootEnabled = PE_parse_boot_argn("nvrmtgp", &tgpArg, sizeof(tgpArg)) && (tgpArg == 1);
    _adapter->tgpAppliedState = -1;
    _adapter->tgpFailCount = 0;
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        for (uint32_t l = 0; l < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++l) {
            _adapter->heads[h].layerCscMatrix[l].m[0][0] = 0x10000;
            _adapter->heads[h].layerCscMatrix[l].m[1][1] = 0x10000;
            _adapter->heads[h].layerCscMatrix[l].m[2][2] = 0x10000;
        }
    }
    if (_adapter->adapterLock == nullptr ||
        _adapter->pmTransitionLock == nullptr ||
        _adapter->pmHookLock == nullptr ||
        _adapter->mmapLock == nullptr ||
        _adapter->displayFlipLock == nullptr ||
        _adapter->displayTopologyLock == nullptr ||
        _adapter->rmTelemetryLock == nullptr ||
        _adapter->eventLock == nullptr ||
        _adapter->nvkmsDeviceLock == nullptr ||
        _adapter->workLoop == nullptr ||
        _adapter->workQueue == nullptr) {
        teardown();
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

    uint32_t pmcBoot0 = 0;
    uint32_t pmcBoot42 = 0;
    bar1Resize(_pciDevice);
    if (!probePciBars(&pmcBoot0, &pmcBoot42)) {
        NVRM_LOG("Failed to probe PCI BARs");
        teardown();
        return false;
    }

    _adapter->info.pmcBoot0 = (pmcBoot0 != 0 && pmcBoot0 != 0xFFFFFFFFU) ? pmcBoot0 : pmcBoot42;
    if (!NVRMOpenRegistry::classifyTuringThroughBlackwell(pmcBoot0,
                                                          pmcBoot42,
                                                          deviceId,
                                                          &_adapter->info.arch,
                                                          &_adapter->info.smVersion,
                                                          &_adapter->info.classes,
                                                          _adapter->info.chipName,
                                                          sizeof(_adapter->info.chipName))) {
        NVRM_LOG("Skipping unsupported non-GSP GPU PCI 10DE:%04X (PMC_BOOT_0=0x%08X, PMC_BOOT_42=0x%08X)",
                 deviceId,
                 pmcBoot0,
                 pmcBoot42);
        teardown();
        return false;
    }

    if (!NVRMOpenRegistry::registerAdapter(_adapter)) {
        NVRM_LOG("Failed to register adapter in NVRMOpenRegistry");
        teardown();
        return false;
    }

    if (!setupInterrupts()) {
        NVRM_LOG("Failed to configure PCIe MSI/MSI-X interrupts");
        teardown();
        return false;
    }

    setupPowerSourceMonitoring();

    if (!bringupGspRm()) {
        NVRM_LOG("GSP-RM initialization failed for %s", _adapter->info.chipName);
        teardown();
        return false;
    }

    if (_powerSourceService != nullptr) {
        refreshPowerSourceFromService(_powerSourceService, true);
        bool acPlugged = true, batteryPresent = false;
        NVRMOpenRegistry::queryPowerSource(&acPlugged, &batteryPresent);
        NVRMOpenRegistry::syncNotebookTgp(_adapter, acPlugged, batteryPresent, true);
    } else {
        bool acPlugged = true, batteryPresent = false;
        NVRMOpenRegistry::queryPowerSource(&acPlugged, &batteryPresent);
        if (batteryPresent) {
            rm_power_source_change_event(nullptr, acPlugged ? 0U : 1U);
            NVRMOpenRegistry::syncNotebookTgp(_adapter, acPlugged, batteryPresent, true);
        }
    }

    PMinit();
    provider->joinPMtree(this);
    registerPowerDriver(this, kNVRMOpenPowerStates, 2);
    _pmInitialized = true;

    if (!bringupNvkmsAndDisplay()) {
        NVRM_LOG("NVKMS display initialization warning (continuing headless/fallback)");
    }

    publishGpuRegistryProperties();

    // With registered framebuffers IOAccelerator needs a VRAM descriptor to reenable clients after a mode change.
    bool canMatch = _fbCount == 0;
    for (uint32_t i = 0; i < _fbCount && !canMatch; ++i) {
        IODeviceMemory *range = _framebuffers[i]->getVRAMRange();
        if (range) {
            canMatch = range->getLength() != 0;
            range->release();
        }
    }
    if (canMatch) {
        _pciDevice->setProperty("LoadAccelerator", kOSBooleanTrue);
        _pciDevice->registerService();
    } else {
        _pciDevice->removeProperty("LoadAccelerator");
        NVRM_LOG("No framebuffer VRAM descriptor available, withholding accelerator matching");
    }

    registerService();
    NVRM_DBG("Started %s at PCI %02x:%02x.%x (BAR0=0x%llx, BAR1=0x%llx [%llu MiB], GSP-RM=%u)",
             _adapter->info.chipName,
             bus,
             dev,
             fn,
             _adapter->info.bar0PhysAddr,
             _adapter->info.bar1PhysAddr,
             _adapter->info.bar1Length >> 20,
             _adapter->info.gspRmActive);
    return true;
}

void NVRMOpen::teardown() {
    if (_pmInitialized) {
        PMstop();
        _pmInitialized = false;
    }
    if (_pciDevice != nullptr) {
        _pciDevice->removeProperty("LoadAccelerator");
    }

    teardownNvkmsAndDisplay();
    teardownPowerSourceMonitoring();
    teardownGspRm();
    teardownInterrupts();

    if (_adapter != nullptr) {
        NVRMOpenRegistry::unregisterAdapter(_adapter);
    }

    clearPciBars();

    if (_adapter != nullptr) {
        if (_adapter->workQueue != nullptr) {
            _adapter->nv.queue = nullptr;
            NVRMOpenRegistry::freeWorkQueue(_adapter->workQueue);
            _adapter->workQueue = nullptr;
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
        if (_adapter->rmTelemetryLock != nullptr) {
            IOLockFree(_adapter->rmTelemetryLock);
            _adapter->rmTelemetryLock = nullptr;
        }
        if (_adapter->displayTopologyLock != nullptr) {
            IOLockFree(_adapter->displayTopologyLock);
            _adapter->displayTopologyLock = nullptr;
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
        if (_adapter->pmTransitionLock != nullptr) {
            IOLockFree(_adapter->pmTransitionLock);
            _adapter->pmTransitionLock = nullptr;
        }
        if (_adapter->adapterLock != nullptr) {
            IOLockFree(_adapter->adapterLock);
            _adapter->adapterLock = nullptr;
        }
        IOFree(_adapter, sizeof(NVRMOpenAdapter));
        _adapter = nullptr;
    }

    if (_pciDevice != nullptr) {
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
    if (_adapter != nullptr &&
        _adapter->rmAdapterInit &&
        __atomic_load_n(&_adapter->nv.is_shutdown, __ATOMIC_ACQUIRE) == NV_FALSE) {
        if (powerStateOrdinal == 0) {
            (void)NVRMOpenRegistry::suspendAdapter(_adapter);
        } else {
            bar1Reapply(_pciDevice);
            (void)NVRMOpenRegistry::resumeAdapter(_adapter);
            if (_powerSourceService != nullptr) {
                refreshPowerSourceFromService(_powerSourceService, true);
            }
        }
    }
    return kIOPMAckImplied;
}

void NVRMOpen::systemWillShutdown(IOOptionBits specifier) {
    if (specifier == kIOMessageSystemWillRestart || specifier == kIOMessageSystemWillPowerOff) {
        stopDisplayClients();
        NVRMOpenRegistry::shutdownAdapter(_adapter);
        if (_pciDevice != nullptr) {
            bar1RestoreFirmware(_pciDevice);
        }
    }
    super::systemWillShutdown(specifier);
}

void NVRMOpen::refreshPowerSourceFromService(IOService *service, bool notifyRm) {
    if (service == nullptr) {
        return;
    }
    bool batteryPresent = false;
    bool acPlugged = true;

    OSObject *battObj = service->copyProperty("BatteryInstalled");
    if (OSBoolean *battBool = OSDynamicCast(OSBoolean, battObj)) {
        batteryPresent = battBool->getValue();
    }
    OSSafeReleaseNULL(battObj);

    if (batteryPresent) {
        OSObject *extObj = service->copyProperty("ExternalConnected");
        if (OSBoolean *extBool = OSDynamicCast(OSBoolean, extObj)) {
            acPlugged = extBool->getValue();
        }
        OSSafeReleaseNULL(extObj);
    }

    const bool changed = NVRMOpenRegistry::updatePowerSourceCache(acPlugged, batteryPresent);
    if (notifyRm && changed && _adapter != nullptr && _adapter->rmAdapterInit) {
        rm_power_source_change_event(nullptr, acPlugged ? 0U : 1U);
        NVRMOpenRegistry::syncNotebookTgp(_adapter, acPlugged, batteryPresent, false);
        NVRM_DBG("Power source sync: ac=%u battery=%u", acPlugged ? 1U : 0U, batteryPresent ? 1U : 0U);
    }
}

bool NVRMOpen::powerSourcePublished(void *target, void *refCon, IOService *newService, IONotifier *notifier) {
    (void)refCon;
    (void)notifier;
    auto *self = static_cast<NVRMOpen *>(target);
    if (self == nullptr || newService == nullptr) {
        return true;
    }
    if (self->_powerSourceService == nullptr) {
        newService->retain();
        self->_powerSourceService = newService;
        self->_powerSourceInterestNotifier =
            newService->registerInterest(gIOGeneralInterest, &NVRMOpen::powerSourceInterest, self, nullptr);
    }
    self->refreshPowerSourceFromService(newService, true);
    return true;
}

IOReturn NVRMOpen::powerSourceInterest(
    void *target, void *refCon, UInt32 messageType, IOService *provider, void *messageArgument, vm_size_t argSize) {
    (void)refCon;
    (void)messageType;
    (void)messageArgument;
    (void)argSize;
    auto *self = static_cast<NVRMOpen *>(target);
    if (self != nullptr && provider != nullptr) {
        self->refreshPowerSourceFromService(provider, true);
    }
    return kIOReturnSuccess;
}

void NVRMOpen::setupPowerSourceMonitoring() {
    bool acPlugged = true, batteryPresent = false;
    NVRMOpenRegistry::queryPowerSource(&acPlugged, &batteryPresent);

    if (OSDictionary *matching = IOService::serviceMatching("IOPMPowerSource")) {
        _powerSourceMatchNotifier = IOService::addMatchingNotification(
            gIOPublishNotification, matching, &NVRMOpen::powerSourcePublished, this, nullptr, 0);
    }
}

void NVRMOpen::teardownPowerSourceMonitoring() {
    if (_powerSourceInterestNotifier != nullptr) {
        _powerSourceInterestNotifier->remove();
        _powerSourceInterestNotifier = nullptr;
    }
    if (_powerSourceMatchNotifier != nullptr) {
        _powerSourceMatchNotifier->remove();
        _powerSourceMatchNotifier = nullptr;
    }
    OSSafeReleaseNULL(_powerSourceService);
}

static uint32_t bar1FindExtCap(IOPCIDevice *pci, uint16_t id) {
    uint32_t off = 0x100;
    for (int hops = 0; off >= 0x100 && off < 0x1000 && hops < 64; ++hops) {
        const uint32_t hdr = pci->extendedConfigRead32(off);
        if (hdr == 0 || hdr == 0xFFFFFFFFU) {
            return 0;
        }
        if ((hdr & 0xFFFFU) == id) {
            return off;
        }
        off = (hdr >> 20) & 0xFFCU;
    }
    return 0;
}

static bool bar1HostWindow(IOService *start, uint64_t *wMin, uint64_t *wMax) {
    bool found = false;
    *wMin = 0;
    *wMax = 0;
    IOService *acpi = nullptr;
    IORegistryEntry *e = start;
    for (int depth = 0; e && depth < 16; ++depth, e = e->getParentEntry(gIOServicePlane)) {
        if (e->metaCast("IOACPIPlatformDevice")) {
            acpi = static_cast<IOService *>(e);
            break;
        }
    }
    if (!acpi) {
        return false;
    }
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
                const uint64_t lo = rd64(i + 14), hi = rd64(i + 22);
                if (lo >= (1ULL << 32) && hi > lo && rd64(i + 30) == 0 && (!found || hi - lo > *wMax - *wMin)) {
                    *wMin = lo;
                    *wMax = hi;
                    found = true;
                }
            }
            i += 3 + len;
        }
    }
    OSSafeReleaseNULL(res);
    return found;
}

struct Bar1Move {
    IOPCIDevice *dev;
    uint8_t reg;
    uint32_t memIndex;
    uint32_t oldLo;
    uint32_t oldHi;
    uint32_t newLo;
    uint32_t newHi;
    uint64_t size;
    uint64_t newAddr;
};

struct Bar1State {
    IOPCIDevice *gpu;
    IOPCIDevice *port;
    uint32_t ctlOff;
    uint32_t oldCtl;
    uint32_t newCtl;
    uint32_t oldPf[3];
    uint32_t newPf[3];
    IOPCIDevice *funcs[8];
    uint32_t nfuncs;
    Bar1Move moves[16];
    uint32_t count;
};

static Bar1State gBar1States[kNVRMMaxAdapters] {};

static inline uint32_t bar1Cfg32(IOPCIDevice *d, uint32_t off) { return d->configRead32(static_cast<UInt8>(off)); }
static inline void bar1Cfg32W(IOPCIDevice *d, uint32_t off, uint32_t v) { d->configWrite32(static_cast<UInt8>(off), v); }
static inline uint16_t bar1Cfg16(IOPCIDevice *d, uint32_t off) { return d->configRead16(static_cast<UInt8>(off)); }
static inline void bar1Cfg16W(IOPCIDevice *d, uint32_t off, uint16_t v) { d->configWrite16(static_cast<UInt8>(off), v); }

static Bar1State *bar1StateFor(IOPCIDevice *gpu, bool create) {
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

static bool bar1ParseArg(uint32_t *mib, bool *useMax) {
    *mib = 0;
    *useMax = false;
    const char *args = PE_boot_args();
    static const char kKey[] = "nvrmbar1=";
    for (const char *p = args; p && *p;) {
        while (*p == ' ') {
            ++p;
        }
        const char *tok = p;
        while (*p && *p != ' ') {
            ++p;
        }
        if (static_cast<size_t>(p - tok) > sizeof(kKey) - 1 && !strncmp(tok, kKey, sizeof(kKey) - 1)) {
            const char *v = tok + sizeof(kKey) - 1;
            if (p - v == 3 && !strncmp(v, "max", 3)) {
                *useMax = true;
                return true;
            }
            uint32_t n = 0;
            for (; v < p && *v >= '0' && *v <= '9' && n < 0x100000U; ++v) {
                n = n * 10U + static_cast<uint32_t>(*v - '0');
            }
            *mib = (v == p) ? n : 0;
            return *mib != 0;
        }
    }
    return false;
}

static bool bar1RangeBusy(IOPCIDevice *gpu, IOPCIDevice *port, uint64_t lo, uint64_t hi) {
    OSDictionary *match = IOService::serviceMatching("IOPCIDevice");
    OSIterator *it = match ? IOService::getMatchingServices(match) : nullptr;
    OSSafeReleaseNULL(match);
    if (!it) {
        return true;
    }
    bool busy = false;
    while (OSObject *o = it->getNextObject()) {
        IOPCIDevice *d = OSDynamicCast(IOPCIDevice, o);
        if (!d || d == port || d->getBusNumber() == gpu->getBusNumber()) {
            continue;
        }
        for (uint32_t i = 0; i < d->getDeviceMemoryCount() && !busy; ++i) {
            IODeviceMemory *m = d->getDeviceMemoryWithIndex(i);
            if (m && m->getLength()) {
                const uint64_t a = m->getPhysicalAddress(), e = a + m->getLength() - 1;
                busy = a <= hi && e >= lo;
            }
        }
        if (!busy && (d->configRead8(static_cast<UInt8>(0x0E)) & 0x7F) == 1) {
            const uint32_t pf = bar1Cfg32(d, 0x24);
            if ((pf & 0xF) == 1) {
                const uint64_t b = (static_cast<uint64_t>(bar1Cfg32(d, 0x28)) << 32) | ((pf & 0xFFF0U) << 16);
                const uint64_t e = (static_cast<uint64_t>(bar1Cfg32(d, 0x2C)) << 32) | (pf & 0xFFF00000U) | 0xFFFFFU;
                busy = b <= e && b <= hi && e >= lo;
            }
        }
        if (busy) {
            NVRM_LOG("BAR1: 0x%llx-0x%llx is used by %02x:%02x.%x", lo, hi, d->getBusNumber(), d->getDeviceNumber(),
                     d->getFunctionNumber());
            break;
        }
    }
    it->release();
    return busy;
}

static bool bar1ReplaceMemory(IOPCIDevice *dev, const Bar1Move *moves, uint32_t count) {
    OSArray *old = dev->getDeviceMemory();
    if (!old) {
        return false;
    }
    OSArray *arr = OSArray::withArray(old);
    if (!arr) {
        return false;
    }
    bool ok = true;
    for (uint32_t i = 0; i < count && ok; ++i) {
        if (moves[i].dev != dev) {
            continue;
        }
        IODeviceMemory *prev = dev->getDeviceMemoryWithIndex(moves[i].memIndex);
        IODeviceMemory *mem = IODeviceMemory::withRange(moves[i].newAddr, static_cast<IOByteCount>(moves[i].size));
        if (!prev || !mem) {
            OSSafeReleaseNULL(mem);
            ok = false;
            break;
        }
        mem->setTag(prev->getTag());
        arr->replaceObject(moves[i].memIndex, mem);
        mem->release();
    }
    if (ok) {
        dev->setDeviceMemory(arr);
    }
    arr->release();
    return ok;
}

static bool bar1Matches(const Bar1State &s, bool wantNew) {
    if (s.gpu->extendedConfigRead32(s.ctlOff) != (wantNew ? s.newCtl : s.oldCtl)) {
        return false;
    }
    for (uint32_t i = 0; i < s.count; ++i) {
        const Bar1Move &m = s.moves[i];
        if ((bar1Cfg32(m.dev, m.reg) & ~0xFU) != ((wantNew ? m.newLo : m.oldLo) & ~0xFU) ||
            bar1Cfg32(m.dev, m.reg + 4U) != (wantNew ? m.newHi : m.oldHi)) {
            return false;
        }
    }
    const uint32_t *pf = wantNew ? s.newPf : s.oldPf;
    return (bar1Cfg32(s.port, 0x24) & 0xFFF0FFF0U) == (pf[0] & 0xFFF0FFF0U) && bar1Cfg32(s.port, 0x28) == pf[1] &&
           bar1Cfg32(s.port, 0x2C) == pf[2];
}

static bool bar1Program(const Bar1State &s, bool wantNew, bool leaveDecodeOff) {
    uint16_t cmd[8] {};
    for (uint32_t i = 0; i < s.nfuncs; ++i) {
        cmd[i] = bar1Cfg16(s.funcs[i], 0x04);
        bar1Cfg16W(s.funcs[i], 0x04, static_cast<uint16_t>(cmd[i] & ~2U));
    }
    s.gpu->extendedConfigWrite32(s.ctlOff, wantNew ? s.newCtl : s.oldCtl);
    for (uint32_t i = 0; i < s.count; ++i) {
        const Bar1Move &m = s.moves[i];
        bar1Cfg32W(m.dev, m.reg, wantNew ? m.newLo : m.oldLo);
        bar1Cfg32W(m.dev, m.reg + 4U, wantNew ? m.newHi : m.oldHi);
    }
    const uint32_t *pf = wantNew ? s.newPf : s.oldPf;
    bar1Cfg32W(s.port, 0x24, 0x0000FFF0U);
    bar1Cfg32W(s.port, 0x28, pf[1]);
    bar1Cfg32W(s.port, 0x2C, pf[2]);
    bar1Cfg32W(s.port, 0x24, pf[0]);
    const bool ok = bar1Matches(s, wantNew);
    for (uint32_t i = 0; i < s.nfuncs; ++i) {
        bar1Cfg16W(s.funcs[i], 0x04, leaveDecodeOff ? static_cast<uint16_t>(cmd[i] & ~6U) : cmd[i]);
    }
    return ok;
}

static void bar1Resize(IOPCIDevice *gpu) {
    uint32_t mib = 0;
    bool useMax = false;
    if (!bar1ParseArg(&mib, &useMax)) {
        return;
    }
    if (!useMax && (mib & (mib - 1))) {
        NVRM_LOG("BAR1: nvrmbar1=%u is not a power of two", mib);
        return;
    }
    Bar1State s {};
    s.gpu = gpu;
    const uint32_t rebar = bar1FindExtCap(gpu, 0x15);
    uint32_t capReg = 0;
    if (rebar) {
        const uint32_t nbars = (gpu->extendedConfigRead32(rebar + 8) >> 5) & 7U;
        for (uint32_t i = 0; i < nbars && i < 6; ++i) {
            if ((gpu->extendedConfigRead32(rebar + 8 + 8 * i) & 7U) == 1) {
                s.ctlOff = rebar + 8 + 8 * i;
                capReg = gpu->extendedConfigRead32(rebar + 4 + 8 * i);
            }
        }
    }
    if (!s.ctlOff) {
        NVRM_LOG("BAR1: no Resizable BAR entry for BAR1");
        return;
    }
    s.oldCtl = gpu->extendedConfigRead32(s.ctlOff);
    const uint32_t curK = (s.oldCtl >> 8) & 0x3F;
    const uint32_t sizes = (capReg >> 4) & 0xFFFFFU;
    uint32_t k = 0;
    if (useMax) {
        for (uint32_t b = 13; b > curK; --b) {
            if (sizes & (1U << b)) {
                k = b;
                break;
            }
        }
    } else {
        k = static_cast<uint32_t>(__builtin_ctz(mib));
    }
    if (k <= curK || k > 19 || !(sizes & (1U << k))) {
        NVRM_LOG("BAR1: nothing to do (current %llu MiB, supported sizes 0x%x)", 1ULL << curK, sizes);
        return;
    }
    const uint64_t newSize = 1ULL << (20 + k);
    s.newCtl = (s.oldCtl & ~0x3F00U) | (k << 8);
    if ((bar1Cfg32(gpu, 0x14) & 7U) != 4U) {
        NVRM_LOG("BAR1: BAR1 is not a 64-bit memory BAR");
        return;
    }

    IORegistryEntry *bridge = gpu->getParentEntry(gIOServicePlane);
    s.port = bridge ? OSDynamicCast(IOPCIDevice, bridge->getParentEntry(gIOServicePlane)) : nullptr;
    UInt8 pcie = 0;
    if (!s.port || !s.port->findPCICapability(static_cast<UInt8>(kIOPCICapabilityIDPCIExpress), &pcie) || !pcie ||
        ((bar1Cfg16(s.port, pcie + 2) >> 4) & 0xFU) != 4U) {
        NVRM_LOG("BAR1: parent is not a PCIe root port");
        return;
    }
    const uint32_t buses = bar1Cfg32(s.port, 0x18);
    if (((buses >> 8) & 0xFFU) != gpu->getBusNumber() || ((buses >> 16) & 0xFFU) != gpu->getBusNumber()) {
        NVRM_LOG("BAR1: root port buses 0x%08x are shared", buses);
        return;
    }
    s.oldPf[0] = bar1Cfg32(s.port, 0x24);
    s.oldPf[1] = bar1Cfg32(s.port, 0x28);
    s.oldPf[2] = bar1Cfg32(s.port, 0x2C);
    if ((s.oldPf[0] & 0xFU) != 1U) {
        NVRM_LOG("BAR1: root port prefetchable window is not 64-bit");
        return;
    }
    const uint64_t oldPfBase = (static_cast<uint64_t>(s.oldPf[1]) << 32) | ((s.oldPf[0] & 0xFFF0U) << 16);
    const uint64_t oldPfLimit = (static_cast<uint64_t>(s.oldPf[2]) << 32) | (s.oldPf[0] & 0xFFF00000U) | 0xFFFFFU;

    uint64_t wMin = 0, wMax = 0;
    if (!bar1HostWindow(gpu, &wMin, &wMax)) {
        NVRM_LOG("BAR1: host bridge has no 64-bit window");
        return;
    }
    uint32_t a = 0x80000008U, b = 0, c = 0, d = 0;
    __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
    const uint32_t physBits = (a & 0xFFU) ? (a & 0xFFU) : 36U;
    if (physBits < 64 && wMax > (1ULL << physBits) - 1) {
        wMax = (1ULL << physBits) - 1;
    }

    OSIterator *it = bridge->getChildIterator(gIOServicePlane);
    if (it) {
        while (OSObject *o = it->getNextObject()) {
            IOPCIDevice *f = OSDynamicCast(IOPCIDevice, o);
            if (!f || s.nfuncs >= 8) {
                continue;
            }
            s.funcs[s.nfuncs++] = f;
            for (uint32_t reg = 0x10; reg <= 0x20 && s.count < 16; reg += 4) {
                const uint32_t lo = bar1Cfg32(f, reg);
                if ((lo & 7U) != 4U) {
                    continue;
                }
                const uint32_t hi = bar1Cfg32(f, reg + 4);
                const uint64_t addr = (static_cast<uint64_t>(hi) << 32) | (lo & ~0xFU);
                reg += 4;
                if (addr < oldPfBase || addr > oldPfLimit) {
                    continue;
                }
                Bar1Move &m = s.moves[s.count];
                m = {};
                m.dev = f;
                m.reg = static_cast<uint8_t>(reg - 4);
                m.oldLo = lo;
                m.oldHi = hi;
                m.memIndex = UINT32_MAX;
                for (uint32_t i = 0; i < f->getDeviceMemoryCount(); ++i) {
                    IODeviceMemory *mem = f->getDeviceMemoryWithIndex(i);
                    if (mem && mem->getPhysicalAddress() == addr) {
                        m.memIndex = i;
                        m.size = mem->getLength();
                    }
                }
                if (f == gpu && m.reg == 0x14) {
                    m.size = newSize;
                }
                if (m.memIndex != UINT32_MAX && m.size && !(m.size & (m.size - 1))) {
                    ++s.count;
                }
            }
        }
        it->release();
    }
    bool haveBar1 = false;
    for (uint32_t i = 0; i < s.count; ++i) {
        haveBar1 |= s.moves[i].dev == gpu && s.moves[i].reg == 0x14;
    }
    if (!haveBar1) {
        NVRM_LOG("BAR1: BAR1 is outside the root port window");
        return;
    }
    for (uint32_t i = 1; i < s.count; ++i) {
        for (uint32_t j = i; j > 0 && s.moves[j].size > s.moves[j - 1].size; --j) {
            Bar1Move t = s.moves[j];
            s.moves[j] = s.moves[j - 1];
            s.moves[j - 1] = t;
        }
    }
    uint64_t span = 0;
    for (uint32_t i = 0; i < s.count; ++i) {
        span = (span + s.moves[i].size - 1) & ~(s.moves[i].size - 1);
        s.moves[i].newAddr = span;
        span += s.moves[i].size;
    }
    span = (span + 0xFFFFFULL) & ~0xFFFFFULL;
    const uint64_t align = s.moves[0].size;
    if (wMax - wMin + 1 < span) {
        NVRM_LOG("BAR1: host window 0x%llx-0x%llx is too small", wMin, wMax);
        return;
    }
    uint64_t base = ((wMax + 1 - span) / align) * align;
    bool placed = false;
    for (int tries = 0; tries < 16 && base >= wMin; ++tries) {
        if (!bar1RangeBusy(gpu, s.port, base, base + span - 1)) {
            placed = true;
            break;
        }
        if (base < align) {
            break;
        }
        base -= align;
    }
    if (!placed) {
        NVRM_LOG("BAR1: no free range in host window 0x%llx-0x%llx", wMin, wMax);
        return;
    }
    uint64_t oldBar1 = 0, newBar1 = 0;
    for (uint32_t i = 0; i < s.count; ++i) {
        Bar1Move &m = s.moves[i];
        m.newAddr += base;
        m.newLo = static_cast<uint32_t>(m.newAddr & 0xFFFFFFF0U) | (m.oldLo & 0xFU);
        m.newHi = static_cast<uint32_t>(m.newAddr >> 32);
        if (m.dev == gpu && m.reg == 0x14) {
            oldBar1 = (static_cast<uint64_t>(m.oldHi) << 32) | (m.oldLo & ~0xFU);
            newBar1 = m.newAddr;
        }
    }
    const uint64_t pfLimit = base + span - 1;
    s.newPf[0] = static_cast<uint32_t>((base >> 16) & 0xFFF0U) | static_cast<uint32_t>(pfLimit & 0xFFF00000U) |
                 (s.oldPf[0] & 0x000F000FU);
    s.newPf[1] = static_cast<uint32_t>(base >> 32);
    s.newPf[2] = static_cast<uint32_t>(pfLimit >> 32);

    IOPlatformExpert *pe = IOService::getPlatform();
    PE_Video con {};
    const uint64_t oldBar1Size = 1ULL << (20 + curK);
    const bool conInBar1 = pe && pe->getConsoleInfo(&con) == kIOReturnSuccess && con.v_baseAddr >= oldBar1 &&
                           con.v_baseAddr < oldBar1 + oldBar1Size;
    if (conInBar1) {
        pe->setConsoleInfo(nullptr, kPEDisableScreen);
    }
    const bool ok = bar1Program(s, true, false);
    if (!ok) {
        bar1Program(s, false, false);
        if (conInBar1) {
            pe->setConsoleInfo(&con, kPEEnableScreen);
        }
        NVRM_LOG("BAR1: readback mismatch, firmware layout restored");
        return;
    }
    for (uint32_t i = 0; i < s.nfuncs; ++i) {
        if (!bar1ReplaceMemory(s.funcs[i], s.moves, s.count)) {
            NVRM_LOG("BAR1: device memory update failed for function %u", s.funcs[i]->getFunctionNumber());
        }
    }
    if (conInBar1) {
        con.v_baseAddr = newBar1 + (con.v_baseAddr - oldBar1);
        pe->setConsoleInfo(&con, kPEBaseAddressChange);
        pe->setConsoleInfo(&con, kPEEnableScreen);
    }
    if (Bar1State *slot = bar1StateFor(gpu, true)) {
        *slot = s;
    }
    gpu->setProperty("NVRMBar1SizeMiB", newSize >> 20, 32);
    NVRM_LOG("BAR1: %llu MiB -> %llu MiB at 0x%llx, root port window 0x%llx-0x%llx", oldBar1Size >> 20, newSize >> 20,
             newBar1, base, pfLimit);
}

static void bar1Reapply(IOPCIDevice *gpu) {
    const Bar1State *s = bar1StateFor(gpu, false);
    if (!s || bar1Matches(*s, true)) {
        return;
    }
    const bool ok = bar1Program(*s, true, false);
    NVRM_LOG("BAR1: layout reapplied after power change (%s)", ok ? "ok" : "readback mismatch");
}

static void bar1RestoreFirmware(IOPCIDevice *gpu) {
    Bar1State *s = bar1StateFor(gpu, false);
    if (!s) {
        return;
    }
    IOPlatformExpert *pe = IOService::getPlatform();
    if (pe) {
        pe->setConsoleInfo(nullptr, kPEDisableScreen);
    }
    bar1Program(*s, false, true);
    s->gpu = nullptr;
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
        if (mem == nullptr) {
            if (i == NV_GPU_BAR_INDEX_REGS || i == NV_GPU_BAR_INDEX_FB) {
                return false;
            }
            continue;
        }
        nv_aperture_t *ap = &_adapter->nv.bars[i];
        ap->cpu_address = mem->getPhysicalAddress();
        ap->size = mem->getLength();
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
    _adapter->info.vramSizeBytes = _adapter->info.bar1Length;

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
        if (regs != nullptr) {
            if (outPmcBoot0 != nullptr) {
                *outPmcBoot0 = regs[0];
            }
            // NV_PMC_BOOT_42 resides at BAR0 + 0xA00.
            if (outPmcBoot42 != nullptr && regPage->getLength() >= 0xA04U) {
                *outPmcBoot42 = regs[0xA00U / sizeof(uint32_t)];
            }
        }
        regPage->release();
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
    if (_adapter->rcTimer != nullptr) {
        _adapter->workLoop->addEventSource(_adapter->rcTimer);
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
    return (handled != NV_FALSE && needBottomHalf != 0);
}

void NVRMOpen::interruptHandler(OSObject *owner, IOInterruptEventSource *sender, int count) {
    (void)sender;
    (void)count;
    auto *self = OSDynamicCast(NVRMOpen, owner);
    if (self == nullptr || self->_adapter == nullptr || !self->_adapter->rmPrivateInit) {
        return;
    }
    rm_isr_bh(nullptr, &self->_adapter->nv);
    rm_isr_bh_unlocked(nullptr, &self->_adapter->nv);
}

void NVRMOpen::rcTimerHandler(OSObject *owner, IOTimerEventSource *sender) {
    auto *self = OSDynamicCast(NVRMOpen, owner);
    if (self == nullptr || self->_adapter == nullptr || !self->_adapter->rmAdapterInit) {
        return;
    }
    rm_run_rc_callback(nullptr, &self->_adapter->nv);
    if (self->_adapter->nv.rc_timer_enabled && sender != nullptr) {
        sender->setTimeoutMS(1000);
    }
}

bool NVRMOpen::bringupGspRm() {
    if (!NVRMOpenRegistry::retainGlobalRm()) {
        NVRM_LOG("rm_init_rm() failed");
        return false;
    }
    _rmGlobalRef = true;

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

    if (!rm_wait_for_bar_firewall(nullptr,
                                  _adapter->info.pciDomain,
                                  _adapter->info.pciBus,
                                  _adapter->info.pciDevice,
                                  _adapter->info.pciFunction,
                                  _adapter->info.pciDeviceId,
                                  _adapter->info.pciSubDeviceId)) {
        NVRM_LOG("Warning: rm_wait_for_bar_firewall() timed out");
    }

    if (!rm_init_adapter(nullptr, &_adapter->nv)) {
        NVRM_LOG("rm_init_adapter() failed (verify gsp_tu10x.bin/gsp_ga10x.bin in Contents/Resources)");
        if ((_adapter->nv.flags & NV_FLAG_TRIGGER_FLR) != 0U) {
            for (uint32_t i = 0; i < _adapter->intrCount; ++i) {
                if (_adapter->intrSources[i] != nullptr) {
                    _adapter->intrSources[i]->disable();
                }
            }
            nv_trigger_gpu_flr(&_adapter->nv);
            _adapter->nv.flags &= ~NV_FLAG_TRIGGER_FLR;
        }
        return false;
    }
    (void)rm_get_gpu_uuid_raw(nullptr, &_adapter->nv);
    _adapter->rmAdapterInit = true;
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
        NVRMOpenRegistry::shutdownGspRmCore(_adapter);
        if (_adapter->rmPrivateInit) {
            rm_free_private_state(nullptr, &_adapter->nv);
            _adapter->rmPrivateInit = false;
        }
        if (_adapter->rmEventLocksInit) {
            rm_destroy_event_locks(nullptr, &_adapter->nv);
            _adapter->rmEventLocksInit = false;
        }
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
    auto *adapter = static_cast<NVRMOpenAdapter *>(event->privateData);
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
        {
            // KAPI dispatches on the event worker, outside kmsLock. Wait for the submit reply before retiring.
            NVScopedLock guard(adapter->displayFlipLock);
            if (!adapter->flipEventsEnabled ||
                event->device != adapter->nvkmsKapiDevice ||
                !NVRMOpenRegistry::currentNvkmsFlip(adapter->nvkmsKapiDevice, headIdx) ||
                !head.flip.occurred(layerIdx, attempt)) {
                return;
            }
            completed = head.flip.submitted;
            for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
                retired[i] = head.retireCachedSurf[i];
                head.retireCachedSurf[i] = nullptr;
            }
            if (head.hasPendingUpdates() && !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
                const IOReturn rc = NVRMOpenRegistry::nvkmsCommitAuxLocked(adapter, headIdx, adapter->nvkmsKapiDevice);
                if (rc != kIOReturnSuccess) {
                    NVRM_DBG("head[%u] deferred color/cursor update failed: 0x%x", headIdx, rc);
                }
            }
        }
        for (auto *surf : retired) {
            if (surf != nullptr) {
                NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(adapter, surf);
            }
        }
        NVRMOpenRegistry::nvkmsNotifyHeadEvent(adapter, headIdx, NVRM_DISPLAY_EVENT_FLIP_OCCURRED, completed);
        return;
    }

    NvKmsKapiDisplay changed = 0;
    if (event->type == NVKMS_EVENT_TYPE_DPY_CHANGED) {
        changed = event->u.displayChanged.display;
    } else if (event->type == NVKMS_EVENT_TYPE_DYNAMIC_DPY_CONNECTED) {
        changed = event->u.dynamicDisplayConnected.display;
    } else if (event->type != NVKMS_EVENT_TYPE_DYNAMIC_DPY_DISCONNECTED) {
        return;
    }
    // A dynamic disconnect has no display payload, so refresh every head.
    const uint32_t numHeads = __atomic_load_n(&adapter->numHeads, __ATOMIC_ACQUIRE);
    for (uint32_t i = 0; i < numHeads && i < NVKMS_KAPI_MAX_HEADS; ++i) {
        auto *fb = __atomic_load_n(&adapter->heads[i].framebuffer, __ATOMIC_ACQUIRE);
        if (fb) {
            fb->handleHotplugEvent(changed);
        }
    }
    NVRM_DBG("hotplug event=%u display=0x%x connectedMask=0x%x",
             event->type,
             changed,
             __atomic_load_n(&adapter->info.displayConnectedMask, __ATOMIC_ACQUIRE));
}

void NVRMOpen::populateConnectorTopology() {
    if (_adapter == nullptr ||
        !_adapter->nvkmsKapiReady ||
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
    for (uint32_t i = 0; i < NVKMS_KAPI_MAX_CONNECTORS; ++i) {
        _adapter->physicalPorts[i].boundHead = -1;
    }

    if (kapi.getConnectorInfo == nullptr) {
        return;
    }

    const uint32_t totalConn =
        (res->numConnectors <= NVKMS_KAPI_MAX_CONNECTORS) ? res->numConnectors : NVKMS_KAPI_MAX_CONNECTORS;
    for (uint32_t i = 0; i < totalConn; ++i) {
        struct NvKmsKapiConnectorInfo ci {};
        if (!kapi.getConnectorInfo(dev, res->connectorHandles[i], &ci)) {
            continue;
        }
        NVRMConnectorEntry &ce = _adapter->connectors[_adapter->connectorCount++];
        ce.handle = ci.handle;
        ce.physicalIndex = ci.physicalIndex;
        ce.type = ci.type;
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
            port->connectorType = ci.type;
            port->boundHead = -1;
        }
        if (port != nullptr) {
            ce.portId = port->portId;
            if (ci.signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP) {
                port->hasDp = true;
                port->dpConnector = ci.handle;
                port->connectorType = ci.type;
            } else {
                port->hasNonDp = true;
                port->nonDpConnector = ci.handle;
                if (!port->hasDp) {
                    port->connectorType = ci.type;
                }
            }
        }
    }
}

bool NVRMOpen::bringupNvkmsAndDisplay() {
    // IOFramebuffer always maps its system aperture WC. Keep compute available without a UC alias.
    if (!NVRMOpenRegistry::displayWriteCombineAllowed()) {
        NVRM_LOG("RM disabled write combining, leaving the console in place and starting headless");
        return false;
    }
    uint32_t headCount = 0;

    if (NVRMOpenRegistry::retainGlobalNvkms()) {
        _nvkmsRef = true;
        memset(&_adapter->nvkmsKapiTable, 0, sizeof(_adapter->nvkmsKapiTable));
        _adapter->nvkmsKapiTable.versionString = "";
        // libnv_modeset_kernel.a is statically linked; an initial mismatch writes its
        // compiled version string back into versionString for the second call.
        NvBool kapiOk = nvKmsKapiGetFunctionsTableInternal(&_adapter->nvkmsKapiTable);
        if (!kapiOk && _adapter->nvkmsKapiTable.versionString != nullptr) {
            kapiOk = nvKmsKapiGetFunctionsTableInternal(&_adapter->nvkmsKapiTable);
        }
        if (kapiOk) {
            struct NvKmsKapiAllocateDeviceParams devParams {};
            devParams.gpuId = _adapter->nv.gpu_id;
            devParams.privateData = _adapter;
            devParams.eventCallback = &NVRMOpen::nvkmsEventCallback;
            _adapter->nvkmsKapiDevice = _adapter->nvkmsKapiTable.allocateDevice(&devParams);
            {
                const IOInterruptState state = IOSimpleLockLockDisableInterrupt(_adapter->nvkmsDeviceLock);
                _adapter->nvkmsKapiRefCount = 0U;
                _adapter->nvkmsKapiDraining = false;
                _adapter->nvkmsKapiReady = (_adapter->nvkmsKapiDevice != nullptr);
                IOSimpleLockUnlockEnableInterrupt(_adapter->nvkmsDeviceLock, state);
            }

            if (_adapter->nvkmsKapiReady) {
                const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
                struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;

                if (kapi.grabOwnership != nullptr && kapi.grabOwnership(dev)) {
                    _adapter->nvkmsOwnerHeld = true;
                }
                _adapter->nvkmsResInfo = static_cast<struct NvKmsKapiDeviceResourcesInfo *>(
                    IOMallocZero(sizeof(struct NvKmsKapiDeviceResourcesInfo)));
                _adapter->displayFlipScratch =
                    static_cast<NVRMDisplayFlipScratch *>(IOMallocZero(sizeof(NVRMDisplayFlipScratch)));
                if (_adapter->nvkmsOwnerHeld &&
                    _adapter->displayFlipScratch &&
                    _adapter->nvkmsResInfo != nullptr &&
                    kapi.getDeviceResourcesInfo != nullptr &&
                    kapi.getDeviceResourcesInfo(dev, _adapter->nvkmsResInfo) &&
                    _adapter->nvkmsResInfo->numHeads > 0) {
                    const NvU32 n = _adapter->nvkmsResInfo->numHeads;
                    headCount = (n <= NVKMS_KAPI_MAX_HEADS) ? n : NVKMS_KAPI_MAX_HEADS;
                    populateConnectorTopology();
                }
                if (!NVRMOpenRegistry::nvkmsAllocQueryClient(_adapter)) {
                    NVRM_LOG("NVKMS device query failed, disabling unverified VRAM scanout imports");
                }
            }
        }
    }

    const uint32_t hwHeadCount = headCount;
    _adapter->numHwHeads = hwHeadCount;

    // Always publish at least one offline framebuffer so IOAcceleratorFamily2 and OpenGL can bind
    // an offline renderer on headless or display-less GPUs without creating a phantom desktop.
    if (headCount == 0) {
        headCount = 1;
    }

    _adapter->info.displayConnectedMask = 0;

    if (hwHeadCount > 0 &&
        _adapter->nvkmsKapiReady &&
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

    // Attach all heads; heads without a connected display stay in kOfflineModeId until hotplug.
    _adapter->numHeads = headCount;
    for (uint32_t h = 0; h < headCount && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        NVDADisplayFramebuffer *fb = NVDADisplayFramebuffer::withAdapter(_adapter, h);
        if (fb != nullptr) {
            if (fb->attach(this)) {
                if (fb->start(this)) {
                    _framebuffers[_fbCount++] = fb;
                    _adapter->heads[h].framebuffer = fb;
                } else {
                    fb->detach(this);
                    fb->release();
                }
            } else {
                fb->release();
            }
        }
    }

    if (hwHeadCount > 0 && _pciDevice != nullptr) {
        NVDC *agdc = NVDC::withAdapter(_adapter);
        if (agdc != nullptr) {
            // Suppress AppleGraphicsDevicePolicy before AppleGraphicsDeviceControl::start().
            agdc->setProperty("NeedsPolicyDriver", kOSBooleanFalse);
            if (agdc->attach(_pciDevice)) {
                if (agdc->start(_pciDevice)) {
                    _agdcService = agdc;
                    _adapter->agdcService = agdc;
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

    NVRM_DBG("Display bringup: hwHeads=%u, ports=%u, framebuffers=%u, agdc=%u, connectedMask=0x%x",
             hwHeadCount,
             _adapter->physicalPortCount,
             _fbCount,
             (_agdcService != nullptr) ? 1U : 0U,
             _adapter->info.displayConnectedMask);
    return _adapter->nvkmsKapiReady;
}

void NVRMOpen::stopDisplayClients() {
    NVRMOpenRegistry::stopDisplayEvents(_adapter);

    if (_agdcService != nullptr) {
        if (_adapter != nullptr) {
            _adapter->agdcService = nullptr;
        }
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

void NVRMOpen::teardownNvkmsAndDisplay() {
    stopDisplayClients();
    if (_adapter != nullptr) {
        NVRMOpenRegistry::teardownNvkmsDevice(_adapter);
        if (_adapter->displayFlipScratch != nullptr) {
            IOFree(_adapter->displayFlipScratch, sizeof(NVRMDisplayFlipScratch));
            _adapter->displayFlipScratch = nullptr;
        }
        if (_adapter->nvkmsResInfo != nullptr) {
            IOFree(_adapter->nvkmsResInfo, sizeof(struct NvKmsKapiDeviceResourcesInfo));
            _adapter->nvkmsResInfo = nullptr;
        }
    }
    if (_nvkmsRef) {
        NVRMOpenRegistry::releaseGlobalNvkms();
        _nvkmsRef = false;
    }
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
    _pciDevice->setProperty("NVDisplayConnectedMask", static_cast<uint64_t>(_adapter->info.displayConnectedMask), 32);
    _pciDevice->setProperty("NVRMArch", static_cast<uint64_t>(_adapter->info.arch), 32);
    _pciDevice->setProperty("NVRMSMVersion", static_cast<uint64_t>(_adapter->info.smVersion), 32);
    _pciDevice->setProperty("NVRMGspActive", _adapter->info.gspRmActive ? kOSBooleanTrue : kOSBooleanFalse);
}
