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

using ProbeState = NVDisplayTopologySnapshot::State;

struct NVProbeTopologyScratch {
    struct Candidate {
        NvKmsKapiDisplay display;
        NvKmsKapiStaticDisplayInfo info;
        const NVRMConnectorEntry *connector;
        uint32_t stream;
        bool panel;
        ProbeState state;
    };

    NVRMOpenAdapter *adapter;
    NvKmsKapiDevice *device;
    NvKmsKapiDynamicDisplayParams dyn;
    NvKmsKapiDisplay displays[NV_DPY_ID_MAX_DPYS_IN_LIST];
    Candidate candidates[NV_DPY_ID_MAX_DPYS_IN_LIST];
    NvU32 count;
    NvU32 pendingDpDisplays;
    NVRMDisplayBinding reserved[NVKMS_KAPI_MAX_HEADS];

    Candidate *find(NvKmsKapiDisplay display) {
        for (NvU32 i = 0; i < count; ++i) {
            if (displays[i] == display)
                return &candidates[i];
        }
        return nullptr;
    }

    void include(NvKmsKapiDisplay display) {
        if (count < NV_DPY_ID_MAX_DPYS_IN_LIST && !find(display))
            displays[count++] = display;
    }

    void includeStreams();
    void readStatic(NvU32 first);
    bool enumerate(NvKmsKapiDisplay filter);
    bool available(const Candidate &candidate, uint32_t head) const;
    ProbeState inspect(Candidate &candidate, NVDisplayTopologySnapshot &snap, bool retained);
    void select(NVDisplayTopologySnapshot *(&snapshots)[NVKMS_KAPI_MAX_HEADS],
                NvKmsKapiDisplay filter,
                NvU32 bootDisplays);
};

enum class DisplayQuery { List, Static, Dynamic, Output, Modes, Connector, Snapshot, Panel, Count };

static void reportDisplayFailure(DisplayQuery stage, NvU32 handle) {
    static constexpr const char *names[] {"getDisplays",
                                          "getStaticDisplayInfo",
                                          "getDynamicDisplayInfo",
                                          "nvkmsReadOutput",
                                          "getDisplayMode",
                                          "DP detection",
                                          "snapshot allocation",
                                          "panel route"};
    static uint32_t failures[static_cast<unsigned>(DisplayQuery::Count)];
    static_assert(sizeof(names) / sizeof(*names) == sizeof(failures) / sizeof(*failures));
    const auto index = static_cast<unsigned>(stage);
    const auto n = __atomic_add_fetch(&failures[index], 1U, __ATOMIC_RELAXED);
    // Report the first failure of each kind and back off exponentially during an event storm.
    if (!(n & (n - 1U)))
        NVRM_LOG("Display probe failed at %s for 0x%x (%u failures)", names[index], handle, n);
}

template <typename Query> static bool queryDisplay(DisplayQuery stage, NvU32 handle, Query query) {
    if (query() || query())
        return true;
    reportDisplayFailure(stage, handle);
    return false;
}

bool NVProbeTopologyScratch::enumerate(NvKmsKapiDisplay filter) {
    const auto &kapi = adapter->nvkmsKapiTable;
    if (!queryDisplay(DisplayQuery::List, filter, [&] {
            count = NV_DPY_ID_MAX_DPYS_IN_LIST;
            return kapi.getDisplays(device, &count, displays) && count <= NV_DPY_ID_MAX_DPYS_IN_LIST;
        }))
        return false;

    // QUERY_DISP excludes dynamic IDs. Targeted events name the changed ID directly.
    if (filter) {
        bool knownStatic = false;
        for (const auto &binding : reserved) {
            knownStatic |= binding.display == filter && !binding.stream;
            if (binding.stream)
                include(binding.display);
        }
        if (!knownStatic)
            include(filter);
    } else {
        includeStreams();
    }
    readStatic(0);
    return true;
}

void NVProbeTopologyScratch::includeStreams() {
    const auto &kapi = adapter->nvkmsKapiTable;
    for (uint32_t i = 0; i < adapter->connectorCount; ++i) {
        const auto &connector = adapter->connectors[i];
        if (connector.signalFormat != NVKMS_CONNECTOR_SIGNAL_FORMAT_DP)
            continue;
        NvKmsKapiConnectorInfo info {};
        // A full scan can see a negative SST or MST reply while DP detection is still pending.
        if (!kapi.getConnectorInfo(device, connector.handle, &info) || !info.dynamicDpyIdListValid) {
            reportDisplayFailure(DisplayQuery::Connector, connector.handle);
            for (const auto &binding : reserved) {
                if (binding.display && binding.connector == connector.handle) {
                    pendingDpDisplays |= binding.display;
                    include(binding.display);
                }
            }
            continue;
        }
        NVDpyId id;
        FOR_ALL_DPY_IDS(id, info.dynamicDpyIdList) { include(nvDpyIdToNvU32(id)); }
    }
}

void NVProbeTopologyScratch::readStatic(NvU32 first) {
    const auto &kapi = adapter->nvkmsKapiTable;
    for (NvU32 i = first; i < count; ++i) {
        auto &c = candidates[i];
        c.display = displays[i];
        if (!queryDisplay(DisplayQuery::Static, c.display, [&] {
                return kapi.getStaticDisplayInfo(device, c.display, &c.info);
            })) {
            c.state = ProbeState::QueryFailed;
            continue;
        }
        c.connector = findConnectorInfo(adapter, c.info.connectorHandle);
        c.panel = isInternalPanel(c.info, c.connector);
        if (c.info.isDpMST) {
            c.stream = mstStream(c.info);
            if (!c.stream || !c.connector || c.connector->signalFormat != NVKMS_CONNECTOR_SIGNAL_FORMAT_DP)
                c.state = ProbeState::Disconnected;
        }
        if (c.info.internal && !c.panel)
            c.state = ProbeState::Disconnected;
    }
}

bool NVProbeTopologyScratch::available(const Candidate &c, uint32_t head) const {
    if (!(c.info.headMask & (1U << head)))
        return false;
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        const auto &other = reserved[h];
        if (h == head || !other.display)
            continue;
        if (other.display == c.display)
            return false;
        if (c.stream && other.stream && c.stream != other.stream && other.connector == c.info.connectorHandle)
            continue;
        if (connectorsIncompatible(adapter, c.info.connectorHandle, other.connector))
            return false;
    }
    return true;
}

ProbeState NVProbeTopologyScratch::inspect(Candidate &c, NVDisplayTopologySnapshot &snap, bool retained) {
    const auto &kapi = adapter->nvkmsKapiTable;
    if (c.panel) {
        NvMuxState route = MUX_STATE_UNKNOWN;
        if (!queryDisplay(DisplayQuery::Panel, c.display, [&] {
                route = NVRMOpenRegistry::nvkmsPanelRoute(adapter, c.display);
                return route == MUX_STATE_DISCRETE || route == MUX_STATE_INTEGRATED;
            }))
            return ProbeState::QueryFailed;
        if (route == MUX_STATE_INTEGRATED)
            return ProbeState::Disconnected;
    }
    const bool confirmLoss = retained && c.connector && c.connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_TMDS;
    bool failed = false;
    bool negative = false;
    // Allow one query retry and one independent TMDS loss confirmation, in either order.
    for (;;) {
        memset(&dyn, 0, sizeof(dyn));
        dyn.handle = c.display;
        const bool probed = kapi.getDynamicDisplayInfo(device, &dyn);
        NVRM_DBG("Display 0x%x attempt %u: query=%u connected=%u EDID=%u",
                 c.display,
                 1U + failed + negative,
                 probed,
                 dyn.connected,
                 dyn.edid.bufferSize);
        if (probed && !dyn.connected) {
            if (pendingDpDisplays & c.display)
                return ProbeState::QueryFailed;
            if (!confirmLoss || negative)
                return ProbeState::Disconnected;
            negative = true;
            continue;
        }
        if (probed && NVRMOpenRegistry::nvkmsReadOutput(adapter, device, dyn, c.connector, snap.output))
            break;
        snap.output = NVRMOutputCaps {};
        if (failed) {
            reportDisplayFailure(probed ? DisplayQuery::Output : DisplayQuery::Dynamic, c.display);
            return ProbeState::QueryFailed;
        }
        failed = true;
    }

    if (!NVDisplayModeCatalog::collectStandard(kapi, device, c.display, snap.modes, snap.modeCount)) {
        NVRMOpenRegistry::nvkmsFinalizeOutput(device, c.display, false);
        reportDisplayFailure(DisplayQuery::Modes, c.display);
        snap.output = NVRMOutputCaps {};
        return ProbeState::QueryFailed;
    }
    if (NVRMOpenRegistry::nvkmsHasValidated420(device, c.display)) {
        snap.output.yuv420 = true;
    }
    // The framebuffer accepts the staged profile only after checking the panel route.
    snap.displayHandle = c.display;
    snap.connectorHandle = c.info.connectorHandle;
    snap.internal = c.panel;
    snap.stream = c.stream;
    if (c.connector) {
        snap.portId = c.connector->portId;
        snap.signalFormat = c.connector->signalFormat;
        snap.avSignalType = avSignalType(*c.connector);
    }
    snap.vrrSupported = dyn.vrrSupported != NV_FALSE;
    snap.edidLength =
        dyn.edid.bufferSize <= NVKMS_KAPI_EDID_BUFFER_SIZE ? dyn.edid.bufferSize : NVKMS_KAPI_EDID_BUFFER_SIZE;
    memcpy(snap.edidData, dyn.edid.buffer, snap.edidLength);
    return ProbeState::Connected;
}

void NVProbeTopologyScratch::select(NVDisplayTopologySnapshot *(&snapshots)[NVKMS_KAPI_MAX_HEADS],
                                    NvKmsKapiDisplay filter,
                                    NvU32 bootDisplays) {
    const auto *changed = filter ? find(filter) : nullptr;
    uint32_t released = 0;
    // Keep unprobed and uncertain routes reserved. Release only confirmed losses in the private plan.
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        auto *snap = snapshots[h];
        if (!snap)
            continue;
        auto &binding = reserved[h];
        snap->state = ProbeState::Disconnected;
        if (!binding.display)
            continue;
        if (changed &&
            changed->display != binding.display &&
            changed->state != ProbeState::QueryFailed &&
            !connectorsIncompatible(adapter, binding.connector, changed->info.connectorHandle)) {
            snap->state = ProbeState::Skipped;
            continue;
        }
        auto *c = find(binding.display);
        if (c) {
            if (c->state == ProbeState::Skipped && available(*c, h))
                c->state = inspect(*c, *snap, true);
            if (c->state == ProbeState::Connected || c->state == ProbeState::QueryFailed) {
                snap->state = c->state;
                if (c->state == ProbeState::Connected)
                    binding = snap->binding();
                continue;
            }
        }
        binding = NVRMDisplayBinding {};
        released |= 1U << h;
    }

    // A stream that arrived while all heads were taken may have no further event of its own.
    if (filter && released) {
        const auto first = count;
        includeStreams();
        readStatic(first);
    }

    enum Priority : unsigned { Boot, Panel, Digital, Analog };
    constexpr Priority priorities[] {Boot, Panel, Digital, Analog};
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        auto *snap = snapshots[h];
        if (!snap || snap->state != ProbeState::Disconnected)
            continue;
        for (auto priority : priorities) {
            for (NvU32 i = 0; i < count; ++i) {
                auto &c = candidates[i];
                if (c.state != ProbeState::Skipped)
                    continue;
                const bool boot = !h && (bootDisplays & c.display);
                const bool analog = c.connector && c.connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_VGA;
                const auto rank = boot ? Boot : c.panel ? Panel : analog ? Analog : Digital;
                if (priority != rank || !available(c, h))
                    continue;
                c.state = inspect(c, *snap, false);
                // An uncertain replacement cannot undo a confirmed loss of the previous route.
                if (c.state == ProbeState::QueryFailed && !(released & (1U << h)))
                    snap->state = c.state;
                if (c.state == ProbeState::Connected) {
                    snap->state = c.state;
                    reserved[h] = snap->binding();
                    break;
                }
            }
            if (snap->state == ProbeState::Connected)
                break;
        }
    }
}

void NVDisplayTopologyController::probe(NVRMOpenAdapter *adapter,
                                        NvKmsKapiDisplay filterDisplay,
                                        bool ownsBootConsole,
                                        NVDisplayTopologySnapshot *(&snapshots)[NVKMS_KAPI_MAX_HEADS]) {
    NVNvkmsDeviceRef dev(adapter);
    if (!dev.get() ||
        !__atomic_load_n(&adapter->numHwHeads, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE))
        return;
    const auto &kapi = adapter->nvkmsKapiTable;
    if (!kapi.getDisplays || !kapi.getStaticDisplayInfo || !kapi.getDynamicDisplayInfo)
        return;
    for (auto *snap : snapshots) {
        if (snap)
            snap->state = ProbeState::QueryFailed;
    }
    auto *scan = static_cast<NVProbeTopologyScratch *>(IOMallocZero(sizeof(NVProbeTopologyScratch)));
    if (!scan) {
        reportDisplayFailure(DisplayQuery::Snapshot, filterDisplay);
        return;
    }
    scan->adapter = adapter;
    scan->device = dev.get();
    {
        NVScopedLock guard(adapter->displayTopologyLock);
        memcpy(scan->reserved, adapter->bindings, sizeof(scan->reserved));
    }
    if (scan->enumerate(filterDisplay)) {
        const auto boot = ownsBootConsole && !__atomic_load_n(&adapter->consoleDisabled, __ATOMIC_ACQUIRE)
                              ? NVRMOpenRegistry::getNvkmsBootDisplays(dev.get())
                              : 0U;
        scan->select(snapshots, filterDisplay, boot);
        NVScopedLock guard(adapter->displayTopologyLock);
        for (NvU32 i = 0; i < scan->count; ++i) {
            const auto &c = scan->candidates[i];
            if (c.panel && c.connector->portId && c.connector->portId <= adapter->physicalPortCount)
                adapter->physicalPorts[c.connector->portId - 1U].internal = true;
        }
    }
    IOFree(scan, sizeof(*scan));
}

bool NVDisplayTopologyController::sameSink(const NVDisplayTopologySnapshot &snap) const {
    return _displayHandle == snap.displayHandle &&
           _connectorHandle == snap.connectorHandle &&
           _stream == snap.stream &&
           _signalFormat == snap.signalFormat &&
           _edidLength == snap.edidLength &&
           !memcmp(_edidData, snap.edidData, _edidLength);
}

NVDisplayTopologyController::Delta NVDisplayTopologyController::applySnapshot(const NVDisplayTopologySnapshot &snap,
                                                                              bool hotplug) {
    const auto length =
        snap.edidLength <= sizeof(_edidData) ? snap.edidLength : static_cast<uint32_t>(sizeof(_edidData));
    const bool connected = snap.state == NVDisplayTopologySnapshot::State::Connected;
    Delta delta {false, false, false};
    delta.newSink = !sameSink(snap) || (hotplug && connected && !_connected);
    delta.changed = delta.newSink || _connected != connected;
    _connected = connected;
    _displayHandle = snap.displayHandle;
    _connectorHandle = snap.connectorHandle;
    _portId = snap.portId;
    _stream = snap.stream;
    _signalFormat = snap.signalFormat;
    _edidLength = length;
    if (_edidLength > 0) {
        memcpy(_edidData, snap.edidData, _edidLength);
    }

    return delta;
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
    if (!_connected || !pci || _edidLength < 128U) {
        return nullptr;
    }
    // IODisplay reads only the base block's extension count, even when HF-EEODB adds blocks.
    const uint32_t visibleLength = 128U * (1U + _edidData[126]);
    if (visibleLength > _edidLength) {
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
                                  edidHash(_edidData, visibleLength));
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
