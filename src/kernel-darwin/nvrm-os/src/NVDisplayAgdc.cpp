//
// NVDisplayAgdc.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <ctrl/ctrl0073/ctrl0073dp.h>
#include <IOKit/IOLib.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"
#include "NVRMOpen/NVAGDC.hpp"

OSDefineMetaClassAndStructors(NVDC, AppleGraphicsDeviceControl);

NVDC *NVDC::withAdapter(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return nullptr;
    }
    auto *agdc = OSTypeAlloc(NVDC);
    if (agdc == nullptr) {
        return nullptr;
    }
    if (!agdc->init()) {
        agdc->release();
        return nullptr;
    }
    agdc->_adapter = adapter;
    return agdc;
}

bool NVDC::start(IOService *provider) {
    if (_adapter == nullptr || provider == nullptr) {
        return false;
    }
    return super::start(provider);
}

void NVDC::stop(IOService *provider) {
    super::stop(provider);
    _adapter = nullptr;
}

NVDADisplayFramebuffer *NVDC::framebufferForIndex(uint32_t index) const {
    if (index >= _adapter->numHeads || index >= NVKMS_KAPI_MAX_HEADS) {
        return nullptr;
    }
    return __atomic_load_n(&_adapter->heads[index].framebuffer, __ATOMIC_ACQUIRE);
}

struct NVPortStream {
    NVRMPhysicalPortEntry physical;
    NVRMDisplayBinding binding;
    NVDADisplayFramebuffer *fb;
    uint32_t head;
    bool connected;
};

static bool findPhysicalPort(NVRMOpenAdapter *adapter, AGDCStreamAddress_t addr, NVPortStream &out) {
    NVScopedLock guard(adapter->displayTopologyLock);
    if (!addr.port || addr.port > adapter->physicalPortCount) {
        return false;
    }
    out.physical = adapter->physicalPorts[addr.port - 1U];
    for (uint32_t h = 0; h < adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        const auto &binding = adapter->bindings[h];
        if (binding.portId != addr.port) {
            continue;
        }
        out.connected = true;
        if (binding.stream == addr.stream) {
            out.binding = binding;
            out.head = h;
            out.fb = __atomic_load_n(&adapter->heads[h].framebuffer, __ATOMIC_ACQUIRE);
            return true;
        }
    }
    // Stream zero can query a physical port but never borrows an MST sink.
    return !addr.stream;
}

static bool portStreamActive(NVRMOpenAdapter *adapter, const NVPortStream &port) {
    if (!port.binding.display) {
        return false;
    }
    // Topology can name a new sink before the old modeset retires.
    NVScopedLock guard(adapter->displayFlipLock);
    return adapter->heads[port.head].drives(port.binding.display);
}

static uint8_t agdcDepthMask(uint32_t depths) {
    // Fold the three encoding lanes and map 6/8/10/12 bpc to the AGDC bit order.
    const uint32_t mask = depths | (depths >> NVRMOutputCaps::k444) | (depths >> NVRMOutputCaps::k422);
    return static_cast<uint8_t>(((mask & 1U) << 2) | ((mask & 6U) >> 1) | (mask & 8U));
}

static void fillAgdcDpLinkConfig(NVRMOpenAdapter *adapter, const NVDisplayLinkState &link, AGDCDPLinkConfig_t *outCfg) {
    memset(outCfg, 0, sizeof(*outCfg));
    outCfg->version = 0x0102U;
    outCfg->maxLinkRate = NV0073_CTRL_CMD_DP_GET_LINK_CONFIG_LINK_BW_8_10GBPS;
    outCfg->maxLaneCount = 4U;
    if (!link.online || !link.display) {
        return;
    }
    outCfg->active = link.active;
    outCfg->maxBpcMask = agdcDepthMask(link.depths);
    // A dual-mode port can drive TMDS. Use the connector when NVKMS has no signal readback.
    const bool hasSignal = link.linkReadbackValid && link.digitalSignal <= NV_KMS_DPY_ATTRIBUTE_DIGITAL_SIGNAL_DSI;
    if (link.isDp && (!hasSignal || link.digitalSignal == NV_KMS_DPY_ATTRIBUTE_DIGITAL_SIGNAL_DISPLAYPORT)) {
        int64_t rate = 0;
        if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
                adapter, link.display, NV_KMS_DPY_ATTRIBUTE_DISPLAYPORT_LINK_RATE, &rate) &&
            rate > 0 &&
            rate <= UINT8_MAX) {
            outCfg->curLinkRate = static_cast<uint8_t>(rate);
            if (outCfg->curLinkRate > outCfg->maxLinkRate) {
                outCfg->maxLinkRate = outCfg->curLinkRate;
            }
        }
        int64_t linkType = 0;
        if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
                adapter, link.display, NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE, &linkType)) {
            if (linkType == NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE_QUAD) {
                outCfg->curLaneCount = 4U;
            } else if (linkType == NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE_DUAL) {
                outCfg->curLaneCount = 2U;
            } else if (linkType == NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE_SINGLE) {
                outCfg->curLaneCount = 1U;
            }
        }
    }
}

IOReturn NVDC::handleVendorInfo(void *outBuf, unsigned long *outSize) {
    if (outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCVendorInfo_t)) {
        return kIOReturnBadArgument;
    }
    auto *vi = static_cast<AGDCVendorInfo_t *>(outBuf);
    memset(vi, 0, sizeof(*vi));
    vi->version = 0x00030000U;
    strlcpy(vi->name, "NVIDIA", sizeof(vi->name));
    vi->vendorID = 0x10DEU;
    vi->vendorType = 2U;
    *outSize = sizeof(AGDCVendorInfo_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleGPUCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCGPUCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *cap = static_cast<AGDCGPUCapability_t *>(outBuf);
    memset(cap, 0, sizeof(*cap));

    uint64_t portMap = 0ULL;
    uint64_t dpPortMap = 0ULL;
    uint64_t mstPortMap = 0ULL;
    uint64_t nonDpPortMap = 0ULL;
    uint32_t dpCount = 0U;
    uint32_t nonDpCount = 0U;

    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount && i < 63U; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            const uint64_t bit = 1ULL << pe.portId;
            portMap |= bit;
            if (pe.hasDp) {
                dpPortMap |= bit;
                if (!pe.internal) {
                    mstPortMap |= bit;
                }
                dpCount++;
            }
            if (pe.hasNonDp) {
                nonDpPortMap |= bit;
                nonDpCount++;
            }
        }
    }

    cap->portMap = portMap;
    cap->mstPortMap = mstPortMap;
    cap->nonDpPortMap = nonDpPortMap;
    cap->dpPortMap = dpPortMap;
    cap->maxNonDpStreams = (nonDpCount > 0U) ? _adapter->numHwHeads : 0U;
    cap->maxDpStreams = (dpCount > 0U) ? _adapter->numHwHeads : 0U;
    cap->maxMstStreams = (mstPortMap != 0) ? _adapter->numHwHeads : 0U;
    cap->maxTotalStreams = _adapter->numHwHeads;
    cap->fbCount = (_adapter->numHeads <= 8U) ? _adapter->numHeads : 8U;
    cap->gpuProviderPtr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_adapter->pciDevice));
    for (uint32_t h = 0; h < cap->fbCount && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        cap->fbPtrs[h] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(framebufferForIndex(h)));
    }
    *outSize = sizeof(AGDCGPUCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleLinkConfig(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCLinkConfig_t)) {
        return kIOReturnBadArgument;
    }
    auto *lc = static_cast<AGDCLinkConfig_t *>(outBuf);
    const uint32_t fbIndex = lc->fbIndex;
    auto *fb = framebufferForIndex(fbIndex);
    if (!fb) {
        return kIOReturnBadArgument;
    }

    const auto link = fb->copyAgdcLinkInfo();
    const auto &t = link.timings;
    memset(lc, 0, sizeof(*lc));
    lc->fbIndex = fbIndex;
    // Detailed timing IDs have the sign bit set.
    if (!link.online || link.modeId == 0 || link.modeId == -1 || link.modeId == NVDisplayModeCatalog::kOfflineModeId) {
        lc->modeID = -1;
        lc->flags = 0x0AULL;
        lc->streamState = 0x80000000U;
    } else {
        lc->modeID = link.modeId;
        // Display sleep disables the stream without releasing its port association.
        lc->flags = 0x0DULL | ((link.active || t.hVisible) ? 0x10ULL : 0ULL);
        lc->pixelClockHz = t.pixelClockHz;
        lc->minPixelClockHz = t.pixelClockHz;
        lc->maxPixelClockHz = t.pixelClockHz;
        lc->hActive = t.hVisible;
        lc->hBlank = (t.hTotal > t.hVisible) ? (t.hTotal - t.hVisible) : 0U;
        lc->hSyncOffset = (t.hSyncStart > t.hVisible) ? (t.hSyncStart - t.hVisible) : 0U;
        lc->hSyncWidth = (t.hSyncEnd > t.hSyncStart) ? (t.hSyncEnd - t.hSyncStart) : 0U;
        lc->vActive = t.vVisible;
        lc->vBlank = (t.vTotal > t.vVisible) ? (t.vTotal - t.vVisible) : 0U;
        lc->vSyncOffset = (t.vSyncStart > t.vVisible) ? (t.vSyncStart - t.vVisible) : 0U;
        lc->vSyncWidth = (t.vSyncEnd > t.vSyncStart) ? (t.vSyncEnd - t.vSyncStart) : 0U;
        lc->verticalBlankingExtension = link.verticalBlankingExtension;
        lc->vrrMaxStretch = link.vrrMaxStretch;
        lc->vrrMaxShrink = link.vrrMaxShrink;
        // The ABI reports transfer range independently of RGB quantization and transport.
        if (link.linkReadbackValid) {
            lc->pixelEncoding = link.encoding;
            lc->bitsPerColorComponent = colorBpcToMask(link.colorBpc);
            lc->colorimetry = linkColorimetry(link.encoding, t.vVisible, link.hdrEnabled);
        }
        lc->dynamicRange = link.hdrEnabled ? kIODynamicRangeHDR10 : kIODynamicRangeSDR;
        lc->streamAddr.port = link.portId;
        lc->streamAddr.stream = link.stream;
        lc->streamState = link.active ? 1U : 0x80000000U;
    }
    *outSize = sizeof(AGDCLinkConfig_t);
    return kIOReturnSuccess;
}

static inline void writeU32(uint8_t *base, size_t off, uint32_t v) { memcpy(base + off, &v, sizeof(v)); }
static inline void writeU64(uint8_t *base, size_t off, uint64_t v) { memcpy(base + off, &v, sizeof(v)); }

IOReturn NVDC::handleExtendedCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr ||
        outBuf == nullptr ||
        outSize == nullptr ||
        *outSize < sizeof(AGDCFBGetExtendedCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *ext = static_cast<AGDCFBGetExtendedCapability_t *>(outBuf);
    auto *fb = framebufferForIndex(ext->fbIndex);
    const uint32_t capType = ext->capType;
    if (!fb) {
        return kIOReturnBadArgument;
    }
    memset(ext->entries, 0, sizeof(ext->entries));
    ext->count = 0U;

    const auto *res = _adapter->nvkmsResInfo;

    // IEEE-754 bit patterns avoid floating-point instructions in kernel mode.
    static constexpr uint32_t kF32Zero = 0x00000000U;
    static constexpr uint32_t kF32One = 0x3F800000U;
    static constexpr uint32_t kCscMin = 0xC1000000U;
    static constexpr uint32_t kCscMax = 0x40FFFFE0U;
    static constexpr uint32_t kPlaneFormats = 0x00070007U;

    switch (capType) {
    case kAGDCExtCapPlaneScaler: {
        // The head scaler operates after composition. Before the first modeset only device limits are known.
        NVRMDisplayHeadInfo input {};
        const bool active =
            NVRMOpenRegistry::nvkmsDisplayGetHeadInfo(_adapter, ext->fbIndex, &input) == kIOReturnSuccess &&
            input.active &&
            input.width &&
            input.height;
        if (!active && (!res || res->caps.maxWidthInPixels < 16U || res->caps.maxHeightInPixels < 16U)) {
            break;
        }
        const uint32_t maxW = active ? input.width : res->caps.maxWidthInPixels;
        const uint32_t maxH = active ? input.height : res->caps.maxHeightInPixels;
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        // The sole advertised plane is opaque and has no selectable blend mode.
        writeU32(e, 0x00, 0x80004U);
        writeU64(e, 0x1C, 2ULL);
        writeU64(e, 0x1A4, 1ULL);

        auto writeLimits = [&](uint8_t *record, uint32_t formats) {
            writeU32(record, 0x00, active ? input.height : 16U);
            writeU32(record, 0x04, active ? input.width : 16U);
            writeU32(record, 0x08, maxH);
            writeU32(record, 0x0C, maxW);
            writeU32(record, 0x10, formats);
            writeU32(record, 0x14, 0x4U);
        };
        writeLimits(e + 0x24, 0x00050005U);
        writeLimits(e + 0x44, 0x00020002U);
        writeLimits(e + 0x1AC, kPlaneFormats);
        break;
    }

    case kAGDCExtCapCSC: {
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        writeU32(e, 0x00, 0x80005U);
        writeU64(e, 0x04, 1ULL);
        writeU64(e, 0x0C, 0x800000000ULL);
        writeU32(e, 0x20, kPlaneFormats);
        writeU32(e, 0x24, kCscMin);
        writeU32(e, 0x28, kCscMax);
        break;
    }

    case kAGDCExtCapGamma: {
        if (!res || !res->lutCaps.olut.supported || !res->lutCaps.olut.lutEntries) {
            break;
        }
        const uint32_t entries = res->lutCaps.olut.lutEntries;
        const uint32_t limit = NVDisplayHeadController::kMaxGammaEntries;
        ext->count = 1U;
        uint8_t *e0 = ext->entries[0];
        writeU32(e0, 0x00, 0x88005U);
        writeU64(e0, 0x04, 1ULL);
        writeU32(e0, 0x10, 0x200U);
        writeU32(e0, 0x20, kF32Zero);
        writeU32(e0, 0x24, kF32One);
        writeU64(e0, 0x28, entries < limit ? entries : limit);
        break;
    }

    case kAGDCExtCapDegamma: {
        if (!res ||
            !res->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.supported ||
            !res->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.lutEntries) {
            break;
        }
        const uint64_t configurations[] {NVRM_DISPLAY_DEGAMMA_SRGB, NVRM_DISPLAY_DEGAMMA_LINEAR};
        for (const auto id : configurations) {
            uint8_t *e = ext->entries[ext->count++];
            writeU32(e, 0x00, 0x80005U);
            writeU64(e, 0x04, 1ULL);
            writeU32(e, 0x10, 1U);
            writeU64(e, 0x18, id);
            writeU32(e, 0x24, kF32One);
            writeU64(e, 0x28, 1ULL);
        }
        break;
    }

    case kAGDCExtCapCursor: {
        const uint32_t maxCursor = fb->cursorDimension();
        if (!maxCursor) {
            break;
        }
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        // The cursor uses input viewport coordinates before the head scaler.
        writeU32(e, 0x00, 0x61U);
        writeU32(e, 0x04, 0x10000U);
        writeU32(e, 0x08, 1U);
        writeU32(e, 0x0C, 1U);
        writeU32(e, 0x10, 1U);
        writeU32(e, 0x14, maxCursor);
        writeU32(e, 0x18, maxCursor);
        break;
    }

    default:
        return kIOReturnUnsupported;
    }

    *outSize = sizeof(AGDCFBGetExtendedCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortStatus(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCPortStatus_t)) {
        return kIOReturnBadArgument;
    }
    auto *ps = static_cast<AGDCPortStatus_t *>(outBuf);
    ps->status = 0U;
    NVPortStream port {};
    if (!findPhysicalPort(_adapter, ps->addr, port)) {
        return kIOReturnNotFound;
    }
    ps->status = port.connected;
    *outSize = sizeof(AGDCPortStatus_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCPortCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *pc = static_cast<AGDCPortCapability_t *>(outBuf);
    const AGDCStreamAddress_t addr = pc->addr;
    memset(pc, 0, sizeof(*pc));
    pc->addr = addr;
    NVPortStream port {};
    if (!findPhysicalPort(_adapter, addr, port)) {
        return kIOReturnNotFound;
    }
    if (port.physical.internal) {
        pc->flags = port.physical.hasDp ? 3U : 0U;
    } else if (port.physical.hasDp) {
        pc->flags = 0x0003141BU;
        pc->flags2 = 0U;
    } else if (port.physical.hdmi6G) {
        pc->flags = 0x01000000U;
        constexpr uint32_t kHdmi6G = 0x09U;
        constexpr uint32_t kYCbCr420 = 0x04U;
        pc->flags2 = kHdmi6G | (port.binding.yuv420 ? kYCbCr420 : 0U);
    }
    *outSize = sizeof(AGDCPortCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortEnabledFeature(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCPortEnabledFeature_t)) {
        return kIOReturnBadArgument;
    }
    auto *pf = static_cast<AGDCPortEnabledFeature_t *>(outBuf);
    const AGDCStreamAddress_t addr = pf->addr;
    memset(pf, 0, sizeof(*pf));
    pf->addr = addr;

    NVPortStream port {};
    if (!findPhysicalPort(_adapter, addr, port)) {
        return kIOReturnNotFound;
    }
    pf->featureFlags = portStreamActive(_adapter, port);
    *outSize = sizeof(AGDCPortEnabledFeature_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleDPStreamConfig(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCDPStreamConfig_t)) {
        return kIOReturnBadArgument;
    }
    auto *cfg = static_cast<AGDCDPStreamConfig_t *>(outBuf);
    NVPortStream port {};
    if (!findPhysicalPort(_adapter, cfg->addr, port)) {
        return kIOReturnNotFound;
    }
    NVDisplayLinkState link {};
    if (port.binding.display) {
        if (!port.fb) {
            return kIOReturnNotReady;
        }
        link = port.fb->copyAgdcLinkInfo();
        if (link.display != port.binding.display || link.portId != cfg->addr.port || link.stream != cfg->addr.stream) {
            return kIOReturnNotReady;
        }
    }
    fillAgdcDpLinkConfig(_adapter, link, &cfg->link);
    *outSize = sizeof(AGDCDPStreamConfig_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleFBDPLinkConfig(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCFBDPLinkConfig_t)) {
        return kIOReturnBadArgument;
    }
    auto *cfg = static_cast<AGDCFBDPLinkConfig_t *>(outBuf);
    auto *fb = framebufferForIndex(cfg->fbIndex);
    if (!fb) {
        return kIOReturnBadArgument;
    }
    const auto link = fb->copyAgdcLinkInfo();
    fillAgdcDpLinkConfig(_adapter, link, &cfg->link);
    *outSize = sizeof(AGDCFBDPLinkConfig_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleVrrCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCVrrCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *vrr = static_cast<AGDCVrrCapability_t *>(outBuf);
    memset(vrr, 0, sizeof(*vrr));
    for (uint32_t h = 0; h < _adapter->numHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        auto *fb = framebufferForIndex(h);
        if (fb != nullptr && fb->isDisplayConnected() && fb->isVrrSupported()) {
            vrr->vrrCapFlags = 1U;
            break;
        }
    }
    *outSize = sizeof(AGDCVrrCapability_t);
    return kIOReturnSuccess;
}

static IOReturn transferI2C(NVRMOpenAdapter *adapter, AGDCI2CStreamAccess_t &packet) {
    packet.status = 1;
    if (!packet.addr.port ||
        packet.address > 0xfe ||
        (packet.address & 1U) ||
        packet.sendBytes > sizeof(packet.send) ||
        packet.replyBytes > sizeof(packet.reply) ||
        (!packet.sendBytes && !packet.replyBytes)) {
        return kIOReturnBadArgument;
    }
    if (packet.replyBytes && packet.sendBytes > 1) {
        return kIOReturnUnsupported;
    }
    NVPortStream port {};
    if (!findPhysicalPort(adapter, packet.addr, port) || !port.fb) {
        return kIOReturnNoDevice;
    }
    IOI2CRequest req {};
    if (packet.replyBytes) {
        req.replyAddress = packet.address;
        req.replyBytes = packet.replyBytes;
        req.replyBuffer = reinterpret_cast<uintptr_t>(packet.reply);
        req.replyTransactionType = kIOI2CSimpleTransactionType;
        if (packet.sendBytes) {
            req.commFlags = kIOI2CUseSubAddressCommFlag;
            req.replySubAddress = packet.send[0];
            req.replyTransactionType = kIOI2CCombinedTransactionType;
        }
    } else {
        req.sendAddress = packet.address;
        req.sendBytes = packet.sendBytes;
        req.sendBuffer = reinterpret_cast<uintptr_t>(packet.send);
        req.sendTransactionType = kIOI2CSimpleTransactionType;
    }
    const auto rc = port.fb->transferI2C(&req, &port.binding);
    packet.replyBytes = req.replyBytes;
    packet.status = rc != kIOReturnSuccess;
    return rc;
}

IOReturn NVDC::handleStreamGetEDID(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCStreamGetEDID_t)) {
        return kIOReturnBadArgument;
    }
    auto *req = static_cast<AGDCStreamGetEDID_t *>(outBuf);
    memset(req->edid, 0, sizeof(req->edid));
    req->status = 1U;

    NVPortStream port {};
    if (!findPhysicalPort(_adapter, req->addr, port)) {
        return kIOReturnBadArgument;
    }
    if (port.fb && port.fb->copyEdidBlock(req->blockIndex, req->edid, &port.binding)) {
        req->status = 0U;
    }
    *outSize = sizeof(AGDCStreamGetEDID_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::vendor_doDeviceAttribute(uint32_t attribute,
                                        unsigned long *inBuf,
                                        unsigned long inSize,
                                        unsigned long *outBuf,
                                        unsigned long *outSize,
                                        IOExternalMethodArguments *args) {
    (void)args;
    if (_adapter == nullptr) {
        return kIOReturnNotReady;
    }

    const unsigned long capacity = outSize ? *outSize : 0;
    const bool set = !outBuf && !capacity;
    auto request = [&]() {
        if (inBuf && outBuf && inBuf != outBuf && inSize && inSize <= capacity) {
            memmove(outBuf, inBuf, inSize);
        }
        return outBuf;
    };
    switch (attribute) {
    case kAGDCRegisterLinkControl:
        return set && inBuf && inSize == 2 * sizeof(uintptr_t) ? kIOReturnUnsupported : kIOReturnBadArgument;
    case kAGDCCallbackCapabilities:
        if (!outBuf ||
            capacity != sizeof(AGDCCallbackCapabilityFlags_t) ||
            (inBuf ? inSize != capacity : inSize != 0)) {
            return kIOReturnBadArgument;
        }
        reinterpret_cast<AGDCCallbackCapabilityFlags_t *>(outBuf)->flags = 0;
        return kIOReturnSuccess;
    case kAGDCI2CStreamAccess:
        if (!inBuf || !outBuf || inSize != sizeof(AGDCI2CStreamAccess_t) || capacity != inSize) {
            return kIOReturnBadArgument;
        }
        return transferI2C(_adapter, *reinterpret_cast<AGDCI2CStreamAccess_t *>(request()));
    case kAGDCI2CCapabilities:
        if (!outBuf || capacity != sizeof(AGDCI2CCapabilities_t) || (inSize && (!inBuf || inSize != capacity))) {
            return kIOReturnBadArgument;
        }
        *reinterpret_cast<AGDCI2CCapabilities_t *>(outBuf) = AGDCI2CCapabilities_t {0, 8, {1, 1, 128}};
        return kIOReturnSuccess;
    case kAGDCAuxStreamTransfer: {
        const auto *aux = reinterpret_cast<const AGDCAuxStreamTransfer_t *>(inBuf);
        if (!aux || !outBuf || inSize != sizeof(*aux) || capacity != sizeof(*aux) || aux->count > sizeof(aux->data)) {
            return kIOReturnBadArgument;
        }
        return kIOReturnUnsupported;
    }
    case kAGDCPortEnableStatus:
    case kAGDCStreamState:
    case kAGDCStreamAssociate: {
        static_assert(sizeof(AGDCStreamAssociate_t) == sizeof(AGDCStreamState_t));
        if (!inBuf || inSize != sizeof(AGDCStreamState_t)) {
            return kIOReturnBadArgument;
        }
        if (set) {
            return kIOReturnUnsupported;
        }
        if (!outBuf || capacity != inSize) {
            return kIOReturnBadArgument;
        }
        if (attribute == kAGDCStreamAssociate) {
            auto *sa = reinterpret_cast<AGDCStreamAssociate_t *>(request());
            auto *fb = framebufferForIndex(sa->fbIndex);
            if (!fb) {
                return kIOReturnBadArgument;
            }
            const auto link = fb->copyAgdcLinkInfo();
            sa->addr = AGDCStreamAddress_t {link.portId, link.stream};
            return kIOReturnSuccess;
        }
        auto *state = reinterpret_cast<AGDCStreamState_t *>(request());
        NVPortStream port {};
        if (!findPhysicalPort(_adapter, state->addr, port)) {
            return kIOReturnNotFound;
        }
        state->value = portStreamActive(_adapter, port);
        return kIOReturnSuccess;
    }
    case kAGDCVendorInfo:
        return handleVendorInfo(outBuf, outSize);

    case kAGDCVendorControllerEnable:
        if (inBuf != nullptr && inSize >= sizeof(uint32_t)) {
            uint32_t val = 0U;
            memcpy(&val, inBuf, sizeof(val));
            _controllerEnabled = val;
        }
        if (outBuf != nullptr && outSize != nullptr && *outSize >= sizeof(uint32_t)) {
            memcpy(outBuf, &_controllerEnabled, sizeof(_controllerEnabled));
            *outSize = sizeof(uint32_t);
        }
        return kIOReturnSuccess;

    case kAGDCGPUCapability:
        return handleGPUCapability(outBuf, outSize);

    case kAGDCLinkConfig:
        return handleLinkConfig(request(), outSize);

    case kAGDCFBGetExtendedCapability:
        return handleExtendedCapability(request(), outSize);

    case kAGDCPortStatus:
        return handlePortStatus(request(), outSize);

    case kAGDCPortCapability:
        return handlePortCapability(request(), outSize);

    case kAGDCPortEnabledFeature:
        return handlePortEnabledFeature(request(), outSize);

    case kAGDCDPStreamConfig:
        return handleDPStreamConfig(request(), outSize);

    case kAGDCFBDPLinkConfig:
        return handleFBDPLinkConfig(request(), outSize);

    case kAGDCFBSDPPacket: {
        const auto *sdp = reinterpret_cast<const AGDCFBSDPPacket_t *>(inBuf);
        if (!set || !sdp || inSize != sizeof(*sdp) || !framebufferForIndex(sdp->fbIndex)) {
            return kIOReturnBadArgument;
        }
        // This packet carries EDR reference white and backlight controls.
        return kIOReturnUnsupported;
    }

    case kAGDCVrrCapability:
        return handleVrrCapability(outBuf, outSize);

    case kAGDCStreamGetEDID:
        return handleStreamGetEDID(request(), outSize);

    default:
        return kIOReturnUnsupported;
    }
}
