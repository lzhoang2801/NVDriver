//
// NVDisplayTopology.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <IOKit/IOLib.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSNumber.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

struct NVProbeTopologyScratch {
    struct NvKmsKapiDynamicDisplayParams dyn;
    struct NvKmsKapiStaticDisplayInfo si;
    NvKmsKapiDisplay displays[NV_DPY_ID_MAX_DPYS_IN_LIST];
    NvKmsKapiConnector otherConnectors[NVKMS_KAPI_MAX_HEADS];
};

static uint32_t findConnectorInfo(const NVRMOpenAdapter *adapter,
                                  NvKmsKapiConnector handle,
                                  const NVRMConnectorEntry **outEntry) {
    if (adapter == nullptr || handle == 0) {
        return 0U;
    }
    for (uint32_t i = 0; i < adapter->connectorCount; ++i) {
        if (adapter->connectors[i].handle == handle) {
            if (outEntry != nullptr) {
                *outEntry = &adapter->connectors[i];
            }
            return adapter->connectors[i].portId;
        }
    }
    return 0U;
}

static bool isInternalPanel(const NvKmsKapiStaticDisplayInfo &info, const NVRMConnectorEntry *connector) {
    if (!info.internal || info.isDpMST || !connector) {
        return false;
    }
    return connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP ||
           connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_LVDS;
}

static bool connectorsIncompatible(const NVRMOpenAdapter *adapter, NvKmsKapiConnector a, NvKmsKapiConnector b) {
    if (adapter == nullptr || a == 0 || b == 0) {
        return false;
    }
    if (a == b) {
        return true;
    }
    const NVRMConnectorEntry *ea = nullptr;
    const NVRMConnectorEntry *eb = nullptr;
    (void)findConnectorInfo(adapter, a, &ea);
    (void)findConnectorInfo(adapter, b, &eb);
    if (ea != nullptr && eb != nullptr) {
        if (ea->physicalIndex == eb->physicalIndex) {
            return true;
        }
        for (uint32_t i = 0; i < ea->numIncompatible; ++i) {
            if (ea->incompatibleHandles[i] == b) {
                return true;
            }
        }
        for (uint32_t i = 0; i < eb->numIncompatible; ++i) {
            if (eb->incompatibleHandles[i] == a) {
                return true;
            }
        }
    }
    return false;
}

static bool nvrmDefaultEdid(const NvU8 *bytes, NvU32 size) {
    // NVIDIA's NVD:0000 fallback is a single 128-byte EDID block.
    return size == 128U && bytes[8] == 0x3a && bytes[9] == 0xc4 && !bytes[10] && !bytes[11];
}

static bool nvrmRestoreDisplayEdid(NvKmsKapiDisplay savedHandle,
                                   const uint8_t *savedEdid,
                                   uint32_t savedSize,
                                   struct NvKmsKapiDynamicDisplayParams *current) {
    static constexpr uint8_t kHeader[] = {0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00};
    if (!current || !savedEdid || !current->connected || current->handle != savedHandle ||
        !nvrmDefaultEdid(current->edid.buffer, current->edid.bufferSize) || savedSize < 128U ||
        savedSize > NVKMS_KAPI_EDID_BUFFER_SIZE || savedSize > sizeof(current->edid.buffer) || (savedSize % 128U) ||
        savedSize / 128U != 1U + savedEdid[126] || memcmp(savedEdid, kHeader, sizeof(kHeader)) != 0 ||
        nvrmDefaultEdid(savedEdid, savedSize)) {
        return false;
    }
    for (uint32_t block = 0; block < savedSize; block += 128U) {
        uint8_t sum = 0;
        for (uint32_t i = 0; i < 128U; ++i) {
            sum = static_cast<uint8_t>(sum + savedEdid[block + i]);
        }
        if (sum != 0) {
            return false;
        }
    }
    memset(current->edid.buffer, 0, sizeof(current->edid.buffer));
    memcpy(current->edid.buffer, savedEdid, savedSize);
    current->edid.bufferSize = static_cast<NvU16>(savedSize);
    current->overrideEdid = NV_TRUE;
    return true;
}

bool NVDisplayTopologyController::init() {
    _refreshLock = IOLockAlloc();
    return _refreshLock != nullptr;
}

void NVDisplayTopologyController::destroy() {
    if (_refreshLock) {
        IOLockFree(_refreshLock);
        _refreshLock = nullptr;
    }
}

bool NVDisplayTopologyController::probe(NVRMOpenAdapter *adapter,
                                        uint32_t headIndex,
                                        bool ownsBootConsole,
                                        NvKmsKapiDisplay filterDisplay,
                                        NVDisplayTopologySnapshot *outSnap,
                                        Scan scan) {
    if (adapter == nullptr ||
        outSnap == nullptr ||
        headIndex >= adapter->numHwHeads ||
        adapter->displayTopologyLock == nullptr) {
        return false;
    }
    NVNvkmsDeviceRef devRef(adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return false;
    }
    memset(outSnap, 0, sizeof(*outSnap));

    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    if (!kapi.getDisplays || !kapi.getStaticDisplayInfo || !kapi.getDynamicDisplayInfo) {
        return false;
    }

    auto *scratch = static_cast<NVProbeTopologyScratch *>(IOMallocZero(sizeof(NVProbeTopologyScratch)));
    if (scratch == nullptr) {
        return false;
    }

    bool probed = false;
    do {
        NVScopedLock topoGuard(adapter->displayTopologyLock);
        if (!adapter->nvkmsKapiReady || __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
            break;
        }
        const NvKmsKapiDisplay prevAssigned = adapter->headAssignedDisplay[headIndex];

        if ((scan == Scan::Retain && !prevAssigned) || (scan == Scan::Assign && prevAssigned)) {
            break;
        }

        // Skip untouched active heads when an unrelated display fires a hotplug event.
        if (filterDisplay &&
            prevAssigned &&
            prevAssigned != filterDisplay &&
            kapi.getStaticDisplayInfo(dev, prevAssigned, &scratch->si)) {
            const auto previous = scratch->si.connectorHandle;
            if (kapi.getStaticDisplayInfo(dev, filterDisplay, &scratch->si) &&
                !connectorsIncompatible(adapter, previous, scratch->si.connectorHandle)) {
                break;
            }
        }

        // A growing list can return success with only a new count. Fetch the entire ID space in one call.
        NvU32 numDisplays = NV_DPY_ID_MAX_DPYS_IN_LIST;
        if (!kapi.getDisplays(dev, &numDisplays, scratch->displays) || numDisplays > NV_DPY_ID_MAX_DPYS_IN_LIST) {
            break;
        }

        // Check which connector handles are currently claimed by other heads to avoid DP++ / resource conflicts.
        for (uint32_t h = 0; h < adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
            if (h == headIndex) {
                continue;
            }
            const NvKmsKapiDisplay otherDpy = adapter->headAssignedDisplay[h];
            if (otherDpy != 0) {
                if (kapi.getStaticDisplayInfo(dev, otherDpy, &scratch->si)) {
                    scratch->otherConnectors[h] = scratch->si.connectorHandle;
                }
            }
        }

        // The first modeset takes every head, so prefer the live firmware output on the console framebuffer.
        const NvKmsKapiDisplay preferredDisplay = prevAssigned ? prevAssigned : _displayHandle;
        const uint32_t bootDisplays =
            ownsBootConsole && !preferredDisplay && !__atomic_load_n(&adapter->consoleDisabled, __ATOMIC_ACQUIRE)
                ? NVRMOpenRegistry::getNvkmsBootDisplays(dev)
                : 0U;

        // Keep a live assignment, then prefer the firmware boot output, then the internal panel, then external outputs.
        const bool hasPass0 = preferredDisplay != 0 || bootDisplays != 0U;
        for (uint32_t pass = hasPass0 ? 0U : 1U; pass < (scan == Scan::Retain ? 1U : 4U) && !outSnap->connected;
             ++pass) {
            for (NvU32 i = 0; i < numDisplays; ++i) {
                const NvKmsKapiDisplay dpy = scratch->displays[i];
                const bool preferred = preferredDisplay ? (dpy == preferredDisplay) : ((bootDisplays & dpy) != 0U);
                if (hasPass0 && (pass == 0U) != preferred) {
                    continue;
                }

                // Skip displays already bound to another head.
                bool claimedByOther = false;
                for (uint32_t h = 0; h < adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
                    if (h != headIndex && adapter->headAssignedDisplay[h] == dpy) {
                        claimedByOther = true;
                        break;
                    }
                }
                if (claimedByOther) {
                    continue;
                }

                if (!kapi.getStaticDisplayInfo(dev, dpy, &scratch->si)) {
                    if (scan == Scan::Retain) {
                        IOFree(scratch, sizeof(*scratch));
                        return false;
                    }
                    continue;
                }
                if (!(scratch->si.headMask & (1U << headIndex))) {
                    continue;
                }
                const NVRMConnectorEntry *connector = nullptr;
                const auto port = findConnectorInfo(adapter, scratch->si.connectorHandle, &connector);
                const bool panel = isInternalPanel(scratch->si, connector);
                const bool analog = connector && connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_VGA;
                if (pass && pass != (panel ? 1U : analog ? 3U : 2U)) {
                    continue;
                }
                if (scratch->si.internal) {
                    if (!panel) {
                        continue;
                    }
                    if (!NVRMOpenRegistry::nvkmsOwnsPanel(adapter, dpy)) {
                        NVRM_LOG("head[%u]: skipping internal panel 0x%x (GPU does not own panel)",
                                 headIndex,
                                 static_cast<unsigned>(dpy));
                        continue;
                    }
                }
                bool conflict = false;
                for (uint32_t h = 0; h < adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
                    if (scratch->otherConnectors[h] &&
                        connectorsIncompatible(adapter, scratch->si.connectorHandle, scratch->otherConnectors[h])) {
                        conflict = true;
                        break;
                    }
                }
                if (conflict) {
                    continue;
                }

                memset(&scratch->dyn, 0, sizeof(scratch->dyn));
                scratch->dyn.handle = dpy;
                if (!kapi.getDynamicDisplayInfo(dev, &scratch->dyn)) {
                    if (scan == Scan::Retain) {
                        IOFree(scratch, sizeof(*scratch));
                        return false;
                    }
                    continue;
                }
                if (!scratch->dyn.connected) {
                    continue;
                }
                if (nvrmRestoreDisplayEdid(_displayHandle, _edidData, _edidLength, &scratch->dyn)) {
                    const bool restored = kapi.getDynamicDisplayInfo(dev, &scratch->dyn) && scratch->dyn.connected;
                    NVRM_LOG("head[%u]: display 0x%x restored %u-byte EDID after NVIDIA fallback -> %s",
                             headIndex,
                             static_cast<unsigned>(dpy),
                             static_cast<unsigned>(scratch->dyn.edid.bufferSize),
                             restored ? "ok" : "not ready");
                    if (!restored) {
                        if (scan == Scan::Retain) {
                            IOFree(scratch, sizeof(*scratch));
                            return false;
                        }
                        continue;
                    }
                }

                outSnap->internal = panel;
                outSnap->connected = true;
                outSnap->displayHandle = dpy;
                outSnap->connectorHandle = scratch->si.connectorHandle;
                outSnap->portId = port;
                if (connector) {
                    outSnap->signalFormat = connector->signalFormat;
                }
                break;
            }
        }

        if (outSnap->connected) {
            outSnap->vrrSupported = (scratch->dyn.vrrSupported != NV_FALSE);
            if (scratch->dyn.edid.bufferSize > 0) {
                outSnap->edidLength = (scratch->dyn.edid.bufferSize <= NVKMS_KAPI_EDID_BUFFER_SIZE)
                                          ? scratch->dyn.edid.bufferSize
                                          : NVKMS_KAPI_EDID_BUFFER_SIZE;
                memcpy(outSnap->edidData, scratch->dyn.edid.buffer, outSnap->edidLength);
            }

            if (!NVRMOpenRegistry::nvkmsReadOutput(
                    adapter, dev, scratch->dyn, outSnap->signalFormat, outSnap->output)) {
                break;
            }
            outSnap->modeCount =
                NVDisplayModeCatalog::collectStandard(kapi, dev, outSnap->displayHandle, outSnap->modes);
        }
        setAssignmentLocked(adapter, headIndex, outSnap->connected ? outSnap : nullptr);
        probed = true;
    } while (false);

    IOFree(scratch, sizeof(NVProbeTopologyScratch));
    return probed;
}

NVDisplayTopologyController::Delta NVDisplayTopologyController::applySnapshot(const NVDisplayTopologySnapshot &snap,
                                                                              bool hotplug) {
    const auto length =
        snap.edidLength <= sizeof(_edidData) ? snap.edidLength : static_cast<uint32_t>(sizeof(_edidData));
    const bool newSink = _displayHandle != snap.displayHandle ||
                         _connectorHandle != snap.connectorHandle ||
                         _signalFormat != snap.signalFormat ||
                         _edidLength != length ||
                         memcmp(_edidData, snap.edidData, length) ||
                         (hotplug && snap.connected);
    const bool changed = newSink || _connected != snap.connected;
    _connected = snap.connected;
    _displayHandle = snap.displayHandle;
    _connectorHandle = snap.connectorHandle;
    _portId = snap.portId;
    _signalFormat = snap.signalFormat;
    _edidLength = length;
    if (_edidLength > 0) {
        memcpy(_edidData, snap.edidData, _edidLength);
    }

    return {newSink, changed};
}

void NVDisplayTopologyController::clearAssignment(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS || adapter->displayTopologyLock == nullptr) {
        return;
    }
    NVScopedLock topoGuard(adapter->displayTopologyLock);
    setAssignmentLocked(adapter, headIndex, nullptr);
}

static void assignHeadLocked(NVRMOpenAdapter *adapter,
                             uint32_t headIndex,
                             NvKmsKapiDisplay display,
                             uint32_t portId,
                             NvKmsConnectorSignalFormat signal,
                             bool internal) {
    adapter->headAssignedDisplay[headIndex] = display;
    for (uint32_t p = 0; p < adapter->physicalPortCount; ++p) {
        auto &port = adapter->physicalPorts[p];
        if (display != 0 && port.portId == portId) {
            port.boundHead = static_cast<int32_t>(headIndex);
            port.internal = internal;
            port.connected = true;
            port.connectedDisplay = display;
            port.activeSignalFormat = signal;
        } else if (port.boundHead == static_cast<int32_t>(headIndex)) {
            port.boundHead = -1;
            port.connected = false;
            port.connectedDisplay = 0;
            port.activeSignalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
        }
    }
}

void NVDisplayTopologyController::restoreAssignment(NVRMOpenAdapter *adapter,
                                                    uint32_t headIndex,
                                                    NvKmsKapiDisplay display,
                                                    uint32_t portId,
                                                    NvKmsConnectorSignalFormat signal,
                                                    bool internal) {
    if (adapter == nullptr || headIndex >= adapter->numHwHeads || display == 0 ||
        adapter->displayTopologyLock == nullptr) {
        return;
    }
    NVScopedLock topoGuard(adapter->displayTopologyLock);
    if (adapter->headAssignedDisplay[headIndex] != 0) {
        return;
    }
    assignHeadLocked(adapter, headIndex, display, portId, signal, internal);
}

void NVDisplayTopologyController::setAssignmentLocked(NVRMOpenAdapter *adapter,
                                                      uint32_t headIndex,
                                                      const NVDisplayTopologySnapshot *sink) {
    assignHeadLocked(adapter,
                     headIndex,
                     sink ? sink->displayHandle : 0,
                     sink ? sink->portId : 0U,
                     sink ? sink->signalFormat : NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN,
                     sink ? sink->internal : false);
}

// IODisplay keys preferences by seed-zero XXH64 over whole EDID blocks, including extensions.
static uint64_t edidHash(const uint8_t *edid, uint32_t length) {
    constexpr uint64_t prime1 = 11400714785074694791ULL;
    constexpr uint64_t prime2 = 14029467366897019727ULL;
    constexpr uint64_t prime3 = 1609587929392839161ULL;
    constexpr uint64_t prime4 = 9650029242287828579ULL;
    const auto round = [](uint64_t lane, uint64_t word) {
        return __builtin_rotateleft64(lane + word * prime2, 31) * prime1;
    };
    uint64_t lanes[4] {prime1 + prime2, prime2, 0, 0 - prime1};
    for (uint32_t offset = 0; offset < length; offset += sizeof(lanes)) {
        for (unsigned i = 0; i < 4; ++i) {
            uint64_t word;
            memcpy(&word, edid + offset + i * sizeof(word), sizeof(word));
            lanes[i] = round(lanes[i], word);
        }
    }
    uint64_t hash = __builtin_rotateleft64(lanes[0], 1) +
                    __builtin_rotateleft64(lanes[1], 7) +
                    __builtin_rotateleft64(lanes[2], 12) +
                    __builtin_rotateleft64(lanes[3], 18);
    for (auto lane : lanes) {
        hash = (hash ^ round(0, lane)) * prime1 + prime4;
    }
    hash += length;
    hash = (hash ^ (hash >> 33)) * prime2;
    hash = (hash ^ (hash >> 29)) * prime3;
    return hash ^ (hash >> 32);
}

const OSSymbol *NVDisplayTopologyController::copyPreferenceKey(IOPCIDevice *pci) const {
    if (!_connected || !pci || _edidLength < 128 || _edidLength != 128U * (1U + _edidData[126])) {
        return nullptr;
    }
    constexpr int capacity = 1024;
    char *path = static_cast<char *>(IOMalloc(capacity));
    if (!path) {
        return nullptr;
    }
    const OSSymbol *key = nullptr;
    int length = capacity;
    if (pci->getPath(path, &length, gIOServicePlane) && length > 0 && length < capacity) {
        const unsigned vendor = (_edidData[8] << 8) | _edidData[9];
        const unsigned product = (_edidData[11] << 8) | _edidData[10];
        const int used = snprintf(
            path + length, capacity - length, "-%x-%x-%llx", vendor, product, edidHash(_edidData, _edidLength));
        if (used > 0 && used < capacity - length) {
            key = OSSymbol::withCString(path);
        }
    }
    IOFree(path, capacity);
    return key;
}

bool NVDisplayTopologyController::copyEdidBlock(uint32_t blockIndex, uint8_t outBlock[128]) const {
    if (!_connected || !outBlock || blockIndex >= _edidLength / 128U) {
        return false;
    }
    memcpy(outBlock, _edidData + blockIndex * 128U, 128U);
    return true;
}

void NVDisplayTopologyController::registerConnectInterrupt(IOFBInterruptProc proc,
                                                           OSObject *target,
                                                           void *ref,
                                                           void **interruptRef) {
    _connectIntr = NVDisplayInterruptSlot {proc, target, ref, true, 0};
    *interruptRef = &_connectIntr;
}

bool NVDisplayTopologyController::unregisterConnectInterrupt(void *interruptRef) {
    if (interruptRef != &_connectIntr) {
        return false;
    }
    stopInterrupts();
    return true;
}

void NVDisplayTopologyController::stopInterrupts() { _connectIntr = NVDisplayInterruptSlot {}; }
bool NVDisplayTopologyController::setConnectInterruptEnabled(void *interruptRef, bool enabled) {
    if (interruptRef != &_connectIntr) {
        return false;
    }
    _connectIntr.enabled = enabled;
    return true;
}

NVDisplayInterruptSlot NVDisplayTopologyController::snapshotConnectInterrupt() const {
    return _connectIntr.enabled ? _connectIntr : NVDisplayInterruptSlot {};
}

void NVDisplayTopologyController::publishBus(IOService *provider, NvKmsConnectorSignalFormat signal) {
    // Publish IOFBI2CInterfaceInfo before IOFramebuffer::open() instantiates IOFramebufferI2CInterface.
    if (OSArray *busArray = OSArray::withCapacity(1)) {
        if (OSDictionary *busDict = OSDictionary::withCapacity(4)) {
            const uint32_t busType =
                (signal == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP) ? kIOI2CBusTypeDisplayPort : kIOI2CBusTypeI2C;
            const uint32_t supportedTypes = (1U << kIOI2CNoTransactionType) |
                                            (1U << kIOI2CSimpleTransactionType) |
                                            (1U << kIOI2CDDCciReplyTransactionType) |
                                            (1U << kIOI2CCombinedTransactionType) |
                                            (1U << kIOI2CDisplayPortNativeTransactionType);
            if (OSNumber *nId = OSNumber::withNumber(0ULL, 32)) {
                busDict->setObject(kIOI2CInterfaceIDKey, nId);
                nId->release();
            }
            if (OSNumber *nType = OSNumber::withNumber(static_cast<uint64_t>(busType), 32)) {
                busDict->setObject(kIOI2CBusTypeKey, nType);
                nType->release();
            }
            if (OSNumber *nTx = OSNumber::withNumber(static_cast<uint64_t>(supportedTypes), 32)) {
                busDict->setObject(kIOI2CTransactionTypesKey, nTx);
                nTx->release();
            }
            if (OSNumber *nFlags = OSNumber::withNumber(static_cast<uint64_t>(kIOI2CUseSubAddressCommFlag), 32)) {
                busDict->setObject(kIOI2CSupportedCommFlagsKey, nFlags);
                nFlags->release();
            }
            busArray->setObject(busDict);
            busDict->release();
        }
        provider->setProperty(kIOFBI2CInterfaceInfoKey, busArray);
        busArray->release();
    }
}

static void sleepMinReplyDelay(uint64_t delay) {
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(delay, &ns);
    if (ns >= 1000000ULL) {
        IOSleep(static_cast<unsigned int>(ns / 1000000ULL));
    } else if (ns >= 1000ULL) {
        IODelay(static_cast<unsigned int>(ns / 1000ULL));
    }
}

static IOReturn completeRequest(IOI2CRequest *request, IOReturn rc) {
    request->result = rc;
    if (rc == kIOReturnSuccess && request->completion != nullptr) {
        request->completion(request);
    }
    return rc;
}

IOReturn NVDisplayTopologyController::transfer(NVRMOpenAdapter *adapter,
                                               NvKmsKapiDisplay dpy,
                                               NvKmsConnectorSignalFormat sigFmt,
                                               IOI2CRequest *request) {
    if (!dpy) {
        request->result = kIOReturnNoDevice;
        return kIOReturnNoDevice;
    }
    const bool isDp = (sigFmt == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
    const bool useSubAddr = ((request->commFlags & kIOI2CUseSubAddressCommFlag) != 0U);
    auto *sendPtr = reinterpret_cast<uint8_t *>(request->sendBuffer);
    auto *replyPtr = reinterpret_cast<uint8_t *>(request->replyBuffer);
    IOReturn rc = kIOReturnSuccess;

    // Native DisplayPort AUX (DPCD 20-bit address).
    if (request->sendTransactionType == kIOI2CDisplayPortNativeTransactionType ||
        request->replyTransactionType == kIOI2CDisplayPortNativeTransactionType) {
        if (!isDp) {
            request->result = kIOReturnUnsupportedMode;
            return kIOReturnUnsupportedMode;
        }
        if (request->sendTransactionType == kIOI2CDisplayPortNativeTransactionType && request->sendBytes > 0U) {
            uint32_t len = request->sendBytes;
            rc = NVRMOpenRegistry::rmDisplayDpAuxNative(adapter, dpy, request->sendAddress, true, sendPtr, &len);
            request->sendBytes = len;
        }
        if (rc == kIOReturnSuccess &&
            request->replyTransactionType == kIOI2CDisplayPortNativeTransactionType &&
            request->replyBytes > 0U) {
            uint32_t len = request->replyBytes;
            rc = NVRMOpenRegistry::rmDisplayDpAuxNative(adapter, dpy, request->replyAddress, false, replyPtr, &len);
            request->replyBytes = len;
        }
        return completeRequest(request, rc);
    }

    // Copy send payload if sendBuffer and replyBuffer overlap so write phase does not corrupt read phase.
    uint8_t *sendStage = sendPtr;
    uint32_t sendStageSize = 0U;
    if (request->sendTransactionType != kIOI2CNoTransactionType &&
        request->replyTransactionType != kIOI2CNoTransactionType &&
        sendPtr != nullptr &&
        replyPtr != nullptr &&
        request->sendBytes > 0U &&
        request->replyBytes > 0U &&
        request->sendBytes <= 4096U) {
        const uintptr_t sendStart = reinterpret_cast<uintptr_t>(sendPtr);
        const uintptr_t replyStart = reinterpret_cast<uintptr_t>(replyPtr);
        const bool rangesOverlap = (sendStart <= replyStart)
                                       ? ((replyStart - sendStart) < static_cast<uintptr_t>(request->sendBytes))
                                       : ((sendStart - replyStart) < static_cast<uintptr_t>(request->replyBytes));
        if (rangesOverlap) {
            sendStage = static_cast<uint8_t *>(IOMalloc(request->sendBytes));
            if (sendStage == nullptr) {
                request->result = kIOReturnNoMemory;
                return kIOReturnNoMemory;
            }
            memcpy(sendStage, sendPtr, request->sendBytes);
            sendStageSize = request->sendBytes;
        }
    }

    const bool combined = (request->sendTransactionType == kIOI2CCombinedTransactionType) ||
                          (request->replyTransactionType == kIOI2CCombinedTransactionType);

    if (isDp) {
        // I2C-over-AUX uses 7-bit slave address (macOS IOI2CRequest stores 8-bit shifted address).
        if (request->sendTransactionType != kIOI2CNoTransactionType) {
            const uint32_t addr7 = (request->sendAddress >> 1) & 0x7FU;
            const bool mot = combined && (request->replyTransactionType != kIOI2CNoTransactionType);
            if (useSubAddr) {
                uint8_t sub = request->sendSubAddress;
                uint32_t one = 1U;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(
                    adapter, dpy, addr7, true, (request->sendBytes > 0U) || mot, &sub, &one);
            }
            if (rc == kIOReturnSuccess && (request->sendBytes > 0U || !useSubAddr)) {
                uint32_t len = request->sendBytes;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(adapter, dpy, addr7, true, mot, sendStage, &len);
                request->sendBytes = len;
            }
        }
        if (rc == kIOReturnSuccess && request->replyTransactionType != kIOI2CNoTransactionType) {
            sleepMinReplyDelay(request->minReplyDelay);
            const uint32_t addr7 = (request->replyAddress >> 1) & 0x7FU;
            if (useSubAddr && request->sendTransactionType == kIOI2CNoTransactionType) {
                uint8_t sub = request->replySubAddress;
                uint32_t one = 1U;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(adapter, dpy, addr7, true, true, &sub, &one);
            }
            if (rc == kIOReturnSuccess) {
                uint32_t len = request->replyBytes;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(adapter, dpy, addr7, false, false, replyPtr, &len);
                request->replyBytes = len;
            }
        }
    } else {
        // Native HDMI/TMDS I2C via NV40_I2C.
        if (combined &&
            request->sendTransactionType != kIOI2CNoTransactionType &&
            request->replyTransactionType != kIOI2CNoTransactionType &&
            request->sendBytes == 1U &&
            sendStage != nullptr &&
            (request->sendAddress & 0xFEU) == (request->replyAddress & 0xFEU)) {
            rc = NVRMOpenRegistry::rmDisplayI2cTransfer(adapter,
                                                        dpy,
                                                        static_cast<uint8_t>(request->replyAddress & 0xFEU),
                                                        true,
                                                        sendStage[0],
                                                        false,
                                                        replyPtr,
                                                        request->replyBytes);
        } else {
            if (request->sendTransactionType != kIOI2CNoTransactionType) {
                rc = NVRMOpenRegistry::rmDisplayI2cTransfer(adapter,
                                                            dpy,
                                                            static_cast<uint8_t>(request->sendAddress & 0xFEU),
                                                            useSubAddr,
                                                            request->sendSubAddress,
                                                            true,
                                                            sendStage,
                                                            request->sendBytes);
            }
            if (rc == kIOReturnSuccess && request->replyTransactionType != kIOI2CNoTransactionType) {
                sleepMinReplyDelay(request->minReplyDelay);
                rc = NVRMOpenRegistry::rmDisplayI2cTransfer(
                    adapter,
                    dpy,
                    static_cast<uint8_t>(request->replyAddress & 0xFEU),
                    useSubAddr && (request->sendTransactionType == kIOI2CNoTransactionType),
                    request->replySubAddress,
                    false,
                    replyPtr,
                    request->replyBytes);
            }
        }
    }

    if (sendStageSize > 0U && sendStage != nullptr) {
        IOFree(sendStage, sendStageSize);
    }

    if (rc == kIOReturnSuccess &&
        request->replyTransactionType == kIOI2CDDCciReplyTransactionType &&
        replyPtr != nullptr &&
        request->replyBytes >= 2U) {
        const uint32_t ddcLen = (static_cast<uint32_t>(replyPtr[1]) & 0x7FU) + 3U;
        if (ddcLen < request->replyBytes) {
            request->replyBytes = ddcLen;
        }
    }

    return completeRequest(request, rc);
}
