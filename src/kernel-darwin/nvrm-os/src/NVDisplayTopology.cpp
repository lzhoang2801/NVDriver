//
// NVDisplayTopology.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <kern/thread.h>
#include <IOKit/IOLib.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSNumber.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"
#include <ctrl/ctrl0073/ctrl0073dp.h>
#include <ctrl/ctrl402c.h>

struct NVProbeTopologyScratch {
    struct NvKmsKapiDynamicDisplayParams dyn;
    struct NvKmsKapiStaticDisplayInfo si;
    NvKmsKapiDisplay displays[NV_DPY_ID_MAX_DPYS_IN_LIST];
};

static const NVRMConnectorEntry *findConnectorInfo(const NVRMOpenAdapter *adapter, NvKmsKapiConnector handle) {
    if (!handle) {
        return nullptr;
    }
    for (uint32_t i = 0; i < adapter->connectorCount; ++i) {
        if (adapter->connectors[i].handle == handle) {
            return &adapter->connectors[i];
        }
    }
    return nullptr;
}

static uint32_t avSignalType(const NVRMConnectorEntry &connector) {
    switch (connector.signalFormat) {
    case NVKMS_CONNECTOR_SIGNAL_FORMAT_DP:
        return kIOFBAVSignalTypeDP;
    case NVKMS_CONNECTOR_SIGNAL_FORMAT_TMDS:
        return connector.type == NVKMS_CONNECTOR_TYPE_DVI_I || connector.type == NVKMS_CONNECTOR_TYPE_DVI_D
                   ? kIOFBAVSignalTypeDVI
                   : kIOFBAVSignalTypeHDMI;
    case NVKMS_CONNECTOR_SIGNAL_FORMAT_VGA:
        return kIOFBAVSignalTypeVGA;
    default:
        return kIOFBAVSignalTypeUnknown;
    }
}

static bool isInternalPanel(const NvKmsKapiStaticDisplayInfo &info, const NVRMConnectorEntry *connector) {
    if (!info.internal || info.isDpMST || !connector) {
        return false;
    }
    return connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP ||
           connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_LVDS;
}

// NVKMS spells the DP relative address in decimal. AGDC packs one nibble per downstream port.
static uint32_t mstStream(const NvKmsKapiStaticDisplayInfo &info) {
    constexpr unsigned kPortBits = 4U;
    uint32_t stream = 0;
    uint32_t port = 0;
    bool digit = false;
    for (char c : info.dpAddress) {
        if (c >= '0' && c <= '9') {
            port = port * 10U + static_cast<uint32_t>(c - '0');
            if (port >= (1U << kPortBits)) {
                return 0;
            }
            digit = true;
            continue;
        }
        if (!digit || (c && c != '.') || stream > (UINT32_MAX >> kPortBits)) {
            return 0;
        }
        stream = (stream << kPortBits) | port;
        if (!c) {
            return stream;
        }
        port = 0;
        digit = false;
    }
    return 0;
}

static bool connectorsIncompatible(const NVRMOpenAdapter *adapter, NvKmsKapiConnector a, NvKmsKapiConnector b) {
    if (adapter == nullptr || a == 0 || b == 0) {
        return false;
    }
    if (a == b) {
        return true;
    }
    const auto *ea = findConnectorInfo(adapter, a);
    const auto *eb = findConnectorInfo(adapter, b);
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
        headIndex >= NVKMS_KAPI_MAX_HEADS ||
        adapter->displayTopologyLock == nullptr) {
        return false;
    }
    NVNvkmsDeviceRef devRef(adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return false;
    }
    memset(outSnap, 0, sizeof(*outSnap));
    outSnap->signalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;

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
        if (!__atomic_load_n(&adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
            break;
        }
        const auto &binding = adapter->bindings[headIndex];
        const auto prevAssigned = binding.display;

        if ((scan == Scan::Retain && !prevAssigned) || (scan == Scan::Assign && prevAssigned)) {
            break;
        }

        // Skip untouched active heads when an unrelated display fires a hotplug event.
        if (filterDisplay &&
            prevAssigned &&
            prevAssigned != filterDisplay &&
            (!binding.stream || kapi.getStaticDisplayInfo(dev, prevAssigned, &scratch->si)) &&
            kapi.getStaticDisplayInfo(dev, filterDisplay, &scratch->si) &&
            !connectorsIncompatible(adapter, binding.connector, scratch->si.connectorHandle)) {
            break;
        }

        // A growing list can return success with only a new count. Fetch the entire ID space in one call.
        NvU32 numDisplays = NV_DPY_ID_MAX_DPYS_IN_LIST;
        if (!kapi.getDisplays(dev, &numDisplays, scratch->displays) || numDisplays > NV_DPY_ID_MAX_DPYS_IN_LIST) {
            break;
        }

        // The first modeset takes every head, so prefer the live firmware output on the console framebuffer.
        const NVRMConnectorEntry *connector = nullptr;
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
                    if (h != headIndex && adapter->bindings[h].display == dpy) {
                        claimedByOther = true;
                        break;
                    }
                }
                if (claimedByOther) {
                    continue;
                }

                if (!kapi.getStaticDisplayInfo(dev, dpy, &scratch->si)) {
                    if (scan == Scan::Retain && !binding.stream) {
                        IOFree(scratch, sizeof(*scratch));
                        return false;
                    }
                    continue;
                }
                if (!(scratch->si.headMask & (1U << headIndex))) {
                    continue;
                }
                connector = findConnectorInfo(adapter, scratch->si.connectorHandle);
                const bool panel = isInternalPanel(scratch->si, connector);
                const bool analog = connector && connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_VGA;
                if (pass && pass != (panel ? 1U : analog ? 3U : 2U)) {
                    continue;
                }
                if (scratch->si.internal && (!panel || !NVRMOpenRegistry::nvkmsOwnsPanel(adapter, dpy))) {
                    continue;
                }
                const auto stream = scratch->si.isDpMST ? mstStream(scratch->si) : 0U;
                if (scratch->si.isDpMST &&
                    (!stream || !connector || connector->signalFormat != NVKMS_CONNECTOR_SIGNAL_FORMAT_DP)) {
                    continue;
                }
                bool conflict = false;
                for (uint32_t h = 0; h < adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
                    const auto &other = adapter->bindings[h];
                    if (h == headIndex || !other.display) {
                        continue;
                    }
                    if (stream &&
                        other.stream &&
                        stream != other.stream &&
                        other.connector == scratch->si.connectorHandle) {
                        continue;
                    }
                    if (connectorsIncompatible(adapter, scratch->si.connectorHandle, other.connector)) {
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
                    if (scan == Scan::Retain && !binding.stream) {
                        IOFree(scratch, sizeof(*scratch));
                        return false;
                    }
                    continue;
                }
                if (!scratch->dyn.connected) {
                    continue;
                }

                outSnap->internal = panel;
                outSnap->connected = true;
                outSnap->displayHandle = dpy;
                outSnap->connectorHandle = scratch->si.connectorHandle;
                outSnap->stream = stream;
                if (connector) {
                    outSnap->portId = connector->portId;
                    outSnap->signalFormat = connector->signalFormat;
                    outSnap->avSignalType = avSignalType(*connector);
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

            if (!NVRMOpenRegistry::nvkmsReadOutput(adapter, dev, scratch->dyn, connector, outSnap->output)) {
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
                         _stream != snap.stream ||
                         _signalFormat != snap.signalFormat ||
                         _edidLength != length ||
                         memcmp(_edidData, snap.edidData, length) ||
                         (hotplug && snap.connected && !_connected);
    const bool changed = newSink || _connected != snap.connected;
    _connected = snap.connected;
    _displayHandle = snap.displayHandle;
    _connectorHandle = snap.connectorHandle;
    _portId = snap.portId;
    _stream = snap.stream;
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

void NVDisplayTopologyController::setAssignmentLocked(NVRMOpenAdapter *adapter,
                                                      uint32_t headIndex,
                                                      const NVDisplayTopologySnapshot *sink) {
    auto &binding = adapter->bindings[headIndex];
    if (!sink) {
        binding = NVRMDisplayBinding {};
        return;
    }
    binding = NVRMDisplayBinding {
        sink->displayHandle, sink->connectorHandle, sink->portId, sink->stream, sink->output.yuv420};
    if (sink->portId && sink->portId <= adapter->physicalPortCount) {
        adapter->physicalPorts[sink->portId - 1U].internal = sink->internal;
    }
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
        const unsigned vendor = (static_cast<unsigned>(_edidData[8]) << 8) | _edidData[9];
        const unsigned product = (static_cast<unsigned>(_edidData[11]) << 8) | _edidData[10];
        const int used = snprintf(path + length,
                                  static_cast<size_t>(capacity - length),
                                  "-%x-%x-%llx",
                                  vendor,
                                  product,
                                  edidHash(_edidData, _edidLength));
        if (used > 0 && used < capacity - length) {
            key = OSSymbol::withCString(path);
        }
    }
    IOFree(path, capacity);
    return key;
}

bool NVDisplayTopologyController::copyEdid(uint32_t offset, uint32_t length, uint8_t *data) const {
    if (!_connected || !data || offset > _edidLength || length > _edidLength - offset) {
        return false;
    }
    memcpy(data, _edidData + offset, length);
    return true;
}

IOReturn NVDisplayTopologyController::registerConnectInterrupt(IOFBInterruptProc proc,
                                                               OSObject *target,
                                                               void *ref,
                                                               void **interruptRef) {
    if (_connectIntr.proc || _connectIntr.inFlight) {
        return kIOReturnBusy;
    }
    _connectIntr = NVDisplayInterruptSlot {proc, target, ref, true, 0};
    *interruptRef = &_connectIntr;
    return kIOReturnSuccess;
}

bool NVDisplayTopologyController::unregisterConnectInterrupt(void *interruptRef, IOLock *gate) {
    if (interruptRef != &_connectIntr) {
        return false;
    }
    stopInterrupts(gate);
    return true;
}

void NVDisplayTopologyController::stopInterrupts(IOLock *gate) {
    _connectIntr.proc = nullptr;
    _connectIntr.target = nullptr;
    _connectIntr.ref = nullptr;
    _connectIntr.enabled = false;
    while (_connectIntr.inFlight && !_connectIntr.proc) {
        IOLockSleep(gate, &_connectIntr, THREAD_UNINT);
    }
}

bool NVDisplayTopologyController::setConnectInterruptEnabled(void *interruptRef, bool enabled) {
    if (interruptRef != &_connectIntr || !_connectIntr.proc) {
        return false;
    }
    _connectIntr.enabled = enabled;
    return true;
}

void NVDisplayTopologyController::notifyConnectInterrupt(IOLock *gate) {
    NVScopedLock guard(gate);
    if (!_connectIntr.enabled) {
        return;
    }
    const auto callback = _connectIntr;
    ++_connectIntr.inFlight;
    guard.unlock();
    callback.proc(callback.target, callback.ref);
    guard.lock();
    if (!--_connectIntr.inFlight && !_connectIntr.proc) {
        IOLockWakeup(gate, &_connectIntr, false);
    }
}

void NVDisplayTopologyController::publishBus(IOService *provider, NvKmsConnectorSignalFormat signal) {
    // Publish IOFBI2CInterfaceInfo before IOFramebuffer::open() instantiates IOFramebufferI2CInterface.
    if (OSArray *busArray = OSArray::withCapacity(1)) {
        if (OSDictionary *busDict = OSDictionary::withCapacity(4)) {
            const bool dp =
                signal == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP || signal == NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
            const uint32_t busType = dp ? kIOI2CBusTypeDisplayPort : kIOI2CBusTypeI2C;
            // IOFramebuffer caches this mask at open. The active route gates native AUX on each request.
            constexpr uint32_t supportedTypes = (1U << kIOI2CNoTransactionType) |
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
    // The caller supplies this delay while the graphics work loop and bus are gated.
    if (ns > NSEC_PER_SEC) {
        ns = NSEC_PER_SEC;
    }
    if (ns >= NSEC_PER_MSEC) {
        IOSleep(static_cast<unsigned>((ns - 1U) / NSEC_PER_MSEC + 1U));
    } else if (ns) {
        IODelay(static_cast<unsigned>((ns - 1U) / NSEC_PER_USEC + 1U));
    }
}

static IOReturn transferDpAuxNative(NVRMOpenAdapter *adapter, NvKmsKapiDisplay dpy, IOI2CRequest &r) {
    const bool send = r.sendTransactionType == kIOI2CDisplayPortNativeTransactionType && r.sendBytes;
    const bool reply = r.replyTransactionType == kIOI2CDisplayPortNativeTransactionType && r.replyBytes;
    constexpr uint32_t kDpcdSize = 1U << 20;
    if ((r.sendTransactionType && r.sendTransactionType != kIOI2CDisplayPortNativeTransactionType) ||
        (r.replyTransactionType && r.replyTransactionType != kIOI2CDisplayPortNativeTransactionType) ||
        (send && (r.sendAddress >= kDpcdSize || r.sendBytes > kDpcdSize - r.sendAddress)) ||
        (reply && (r.replyAddress >= kDpcdSize || r.replyBytes > kDpcdSize - r.replyAddress))) {
        return kIOReturnBadArgument;
    }
    if (send) {
        const auto rc = NVRMOpenRegistry::rmDisplayDpAuxNative(
            adapter, dpy, r.sendAddress, true, reinterpret_cast<uint8_t *>(r.sendBuffer), &r.sendBytes);
        if (rc != kIOReturnSuccess || !reply) {
            return rc;
        }
        sleepMinReplyDelay(r.minReplyDelay);
    }
    return reply ? NVRMOpenRegistry::rmDisplayDpAuxNative(
                       adapter, dpy, r.replyAddress, false, reinterpret_cast<uint8_t *>(r.replyBuffer), &r.replyBytes)
                 : kIOReturnSuccess;
}

static IOReturn transferDpAuxI2c(
    NVRMOpenAdapter *adapter, NvKmsKapiDisplay dpy, IOI2CRequest &r, uint8_t *data, bool combined, bool useSubAddr) {
    const bool reply = r.replyTransactionType != kIOI2CNoTransactionType;
    const uint32_t addr = r.replyAddress >> 1;
    if (r.sendTransactionType != kIOI2CNoTransactionType) {
        const uint32_t prefix = useSubAddr ? 1U : 0U;
        uint32_t len = r.sendBytes + prefix;
        const auto rc =
            NVRMOpenRegistry::rmDisplayDpAuxI2c(adapter, dpy, r.sendAddress >> 1, true, combined && reply, data, &len);
        r.sendBytes = len >= prefix ? len - prefix : 0U;
        if (rc != kIOReturnSuccess || !reply) {
            return rc;
        }
        sleepMinReplyDelay(r.minReplyDelay);
    } else if (reply && useSubAddr) {
        uint32_t one = 1;
        const auto rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(adapter, dpy, addr, true, true, &r.replySubAddress, &one);
        if (rc != kIOReturnSuccess) {
            return rc;
        }
    }
    return reply ? NVRMOpenRegistry::rmDisplayDpAuxI2c(
                       adapter, dpy, addr, false, false, reinterpret_cast<uint8_t *>(r.replyBuffer), &r.replyBytes)
                 : kIOReturnSuccess;
}

static IOReturn transferTmdsI2c(
    NVRMOpenAdapter *adapter, NvKmsKapiDisplay dpy, IOI2CRequest &r, uint8_t *data, bool combined, bool useSubAddr) {
    constexpr uint32_t kAddressMask = UINT8_MAX & ~1U;
    const auto writeAddr = static_cast<uint8_t>(r.sendAddress & kAddressMask);
    const auto readAddr = static_cast<uint8_t>(r.replyAddress & kAddressMask);
    auto *buffer = reinterpret_cast<uint8_t *>(r.replyBuffer);
    const bool send = r.sendTransactionType != kIOI2CNoTransactionType;
    const bool reply = r.replyTransactionType != kIOI2CNoTransactionType;
    if (send) {
        if (combined && reply && !useSubAddr && !r.minReplyDelay && r.sendBytes == 1U && writeAddr == readAddr) {
            return NVRMOpenRegistry::rmDisplayI2cTransfer(
                adapter, dpy, readAddr, true, data[0], false, buffer, r.replyBytes);
        }
        const auto rc = NVRMOpenRegistry::rmDisplayI2cTransfer(
            adapter, dpy, writeAddr, useSubAddr, r.sendSubAddress, true, data, r.sendBytes);
        if (rc != kIOReturnSuccess || !reply) {
            return rc;
        }
        sleepMinReplyDelay(r.minReplyDelay);
    }
    return reply ? NVRMOpenRegistry::rmDisplayI2cTransfer(
                       adapter, dpy, readAddr, useSubAddr && !send, r.replySubAddress, false, buffer, r.replyBytes)
                 : kIOReturnSuccess;
}

static IOReturn transferLocked(NVRMOpenAdapter *adapter,
                               NvKmsKapiDisplay dpy,
                               NvKmsConnectorSignalFormat sigFmt,
                               IOI2CRequest *request) {
    if (!dpy) {
        return kIOReturnNoDevice;
    }
    const bool isDp = sigFmt == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP;
    const bool send = request->sendTransactionType != kIOI2CNoTransactionType;
    const bool reply = request->replyTransactionType != kIOI2CNoTransactionType;
    auto *sendPtr = reinterpret_cast<uint8_t *>(request->sendBuffer);
    auto *replyPtr = reinterpret_cast<uint8_t *>(request->replyBuffer);
    if ((send && request->sendBytes && !sendPtr) || (reply && request->replyBytes && !replyPtr)) {
        return kIOReturnBadArgument;
    }
    if (request->sendTransactionType == kIOI2CDisplayPortNativeTransactionType ||
        request->replyTransactionType == kIOI2CDisplayPortNativeTransactionType) {
        return isDp ? transferDpAuxNative(adapter, dpy, *request) : kIOReturnUnsupportedMode;
    }
    const bool useSubAddr = (request->commFlags & kIOI2CUseSubAddressCommFlag) != 0U;
    const uint32_t prefix = isDp && useSubAddr && send ? 1U : 0U;
    const uint32_t limit = isDp ? NV0073_CTRL_DP_AUXCH_I2C_TRANSFER_MAX_DATA_SIZE : NV402C_CTRL_I2C_MESSAGE_LENGTH_MAX;
    if ((send && (request->sendAddress > UINT8_MAX || request->sendBytes > limit - prefix)) ||
        (reply && (request->replyAddress > UINT8_MAX || request->replyBytes > limit))) {
        return kIOReturnBadArgument;
    }

    // IOI2C may share the send and reply buffers. Stage an AUX subaddress in the same write as its data.
    const auto from = reinterpret_cast<uintptr_t>(sendPtr);
    const auto to = reinterpret_cast<uintptr_t>(replyPtr);
    const bool overlap = send &&
                         reply &&
                         request->sendBytes &&
                         request->replyBytes &&
                         (from <= to ? to - from < request->sendBytes : from - to < request->replyBytes);
    uint8_t *sendStage = sendPtr;
    uint32_t sendStageSize = 0U;
    if (prefix || overlap) {
        sendStageSize = request->sendBytes + prefix;
        sendStage = static_cast<uint8_t *>(IOMalloc(sendStageSize));
        if (!sendStage) {
            return kIOReturnNoMemory;
        }
        if (prefix) {
            sendStage[0] = request->sendSubAddress;
        }
        if (request->sendBytes) {
            memcpy(sendStage + prefix, sendPtr, request->sendBytes);
        }
    }

    const bool combined = (request->sendTransactionType == kIOI2CCombinedTransactionType) ||
                          (request->replyTransactionType == kIOI2CCombinedTransactionType);

    const auto rc = isDp ? transferDpAuxI2c(adapter, dpy, *request, sendStage, combined, useSubAddr)
                         : transferTmdsI2c(adapter, dpy, *request, sendStage, combined, useSubAddr);
    if (sendStageSize) {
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

    return rc;
}

IOReturn NVDADisplayFramebuffer::transferI2C(IOI2CRequest *request, const NVRMDisplayBinding *expected) {
    NVScopedLock guard(_fbLock);
    IOReturn rc = kIOReturnNotReady;
    if (_stopping || (expected && !_topology.matches(*expected))) {
        rc = kIOReturnNoDevice;
    } else if (_topology.stream()) {
        // Dynamic MST IDs are not RM AUX addresses. NVKMS has already read the remote sink's EDID.
        constexpr uint32_t kEdidAddress = 0xA0U;
        const bool sub = (request->commFlags & kIOI2CUseSubAddressCommFlag) != 0;
        const auto type = request->sendTransactionType;
        const auto *offset = reinterpret_cast<const uint8_t *>(request->sendBuffer);
        const bool writeOffset = (type == kIOI2CSimpleTransactionType || type == kIOI2CCombinedTransactionType) &&
                                 !sub &&
                                 request->sendAddress == kEdidAddress &&
                                 request->sendBytes == 1 &&
                                 offset;
        rc = kIOReturnUnsupported;
        if ((request->replyAddress & ~1U) == kEdidAddress &&
            request->replyBytes &&
            (request->replyTransactionType == kIOI2CSimpleTransactionType ||
             request->replyTransactionType == kIOI2CCombinedTransactionType) &&
            (writeOffset || (type == kIOI2CNoTransactionType && sub))) {
            rc = _topology.copyEdid(writeOffset ? *offset : request->replySubAddress,
                                    request->replyBytes,
                                    reinterpret_cast<uint8_t *>(request->replyBuffer))
                     ? kIOReturnSuccess
                     : kIOReturnBadArgument;
        }
    } else {
        const auto display = _topology.displayHandle();
        const auto signal = _topology.signalFormat();
        guard.unlock();
        NVScopedLock bus(_adapter->displayI2cLock);
        if (!__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            rc = transferLocked(_adapter, display, signal, request);
        }
    }
    guard.unlock();
    request->result = rc;
    if (rc == kIOReturnSuccess && request->completion) {
        request->completion(request);
    }
    return rc;
}
