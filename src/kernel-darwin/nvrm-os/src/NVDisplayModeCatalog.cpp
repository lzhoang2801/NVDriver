//
// NVDisplayModeCatalog.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <IOKit/graphics/IOGraphicsTypes.h>
#include <IOKit/ndrvsupport/IOMacOSVideo.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSData.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

extern "C" {
#include <nvos.h>
}

bool NVDisplayModeCatalog::init(const NVRMOpenAdapter &adapter) {
    _accelerated = !__atomic_load_n(&adapter.displayOnly, __ATOMIC_ACQUIRE);
    const uint64_t window = adapter.info.bar1Length;
    const uint64_t rm = adapter.bar1StaticBytes ? adapter.bar1StaticBytes : adapter.bar1DynamicBytes;
    _cpuFrameLimit = rm && rm < window ? rm : window;
    _standard = static_cast<NVDisplayModeEntry *>(IOMallocZero(sizeof(*_standard) * kMaxDisplayModes));
    return _standard != nullptr;
}

bool NVDisplayModeCatalog::disableAcceleration() {
    if (!_accelerated)
        return false;
    _accelerated = false;
    filterCpuModes();
    // Detailed timings may have been validated for compositor scaling or rotation.
    clearDetailed();
    return true;
}

void NVDisplayModeCatalog::destroy() {
    if (_standard) {
        IOFree(_standard, sizeof(*_standard) * kMaxDisplayModes);
        _standard = nullptr;
    }
    if (_detailed) {
        IOFree(_detailed, sizeof(*_detailed) * _detailedCapacity);
        _detailedCapacity = 0;
        _detailed = nullptr;
    }
    _count = 0;
    clearDetailed();
}

uint32_t NVDisplayModeCatalog::collectStandard(const NvKmsKapiFunctionsTable &kapi,
                                               NvKmsKapiDevice *dev,
                                               NvKmsKapiDisplay display,
                                               StandardModes &modes) {
    if (!kapi.getDisplayMode) {
        return 0;
    }
    uint32_t count = 0;
    for (NvU32 index = 0; count < kMaxDisplayModes; ++index) {
        auto &entry = modes[count];
        entry = NVDisplayModeEntry {};
        NvBool valid = NV_FALSE;
        NvBool preferred = NV_FALSE;
        const int more = kapi.getDisplayMode(dev, display, index, &entry.kapiMode, &valid, &preferred);
        if (more < 0) {
            break;
        }
        const auto &t = entry.kapiMode.timings;
        if (valid && t.hVisible && t.vVisible) {
            entry.modeId = static_cast<IODisplayModeID>(++count);
            entry.width = t.hVisible;
            entry.height = t.vVisible;
            entry.refreshHz16_16 = static_cast<uint32_t>((static_cast<uint64_t>(t.refreshRate) << 16) / 1000ULL);
            entry.strideBytes = alignPitch256(entry.width, 4U);
            entry.hasKapiMode = true;
            entry.preferred = preferred != NV_FALSE;
        }
        if (more == 0) {
            break;
        }
    }
    return count;
}

static uint64_t cpuFrameBytes(const NVDisplayModeEntry &mode) {
    const auto logical = static_cast<uint64_t>(mode.strideBytes) * mode.height;
    const auto bytes = scanoutCapacity(mode.scanoutWidth(), mode.scanoutHeight(), sizeof(uint32_t), logical);
    constexpr uint64_t kMask = NV_VASPACE_BIG_PAGE_SIZE_64K - 1;
    return (bytes + kMask) & ~kMask;
}

void NVDisplayModeCatalog::replaceStandard(const NVDisplayModeEntry *modes, uint32_t count) {
    _count = count < kMaxDisplayModes ? count : kMaxDisplayModes;
    for (uint32_t i = 0; i < _count; ++i) {
        _standard[i] = modes[i];
        _standard[i].modeId = static_cast<IODisplayModeID>(i + 1);
    }
    if (!_accelerated)
        filterCpuModes();
}

void NVDisplayModeCatalog::filterCpuModes() {
    uint32_t accepted = 0;
    const NVDisplayModeEntry *smallest = nullptr;
    for (uint32_t i = 0; i < _count; ++i) {
        const auto &mode = _standard[i];
        if (mode.hasKapiMode && cpuFrameBytes(mode) > _cpuFrameLimit) {
            if (!accepted && (!smallest || cpuFrameBytes(mode) < cpuFrameBytes(*smallest)))
                smallest = &mode;
            continue;
        }
        _standard[accepted++] = mode;
    }
    _count = accepted;
    if (!_count && smallest) {
        _standard[0] = *smallest;
        _count = 1;
    }
}

const NVDisplayModeEntry *NVDisplayModeCatalog::preferredMode() const {
    for (uint32_t i = 0; i < _count; ++i) {
        if (_standard[i].preferred) {
            return &_standard[i];
        }
    }
    return _count ? _standard : nullptr;
}

const NVDisplayModeEntry *NVDisplayModeCatalog::smallestMode(IODisplayModeID failedMode) const {
    const NVDisplayModeEntry *smallest = nullptr;
    for (uint32_t i = 0; i < _count; ++i) {
        if (!_standard[i].hasKapiMode || _standard[i].modeId == failedMode)
            continue;
        if (!smallest || cpuFrameBytes(_standard[i]) < cpuFrameBytes(*smallest))
            smallest = &_standard[i];
    }
    return smallest;
}

bool NVDisplayModeCatalog::sameSignalTimings(const NvKmsKapiDisplayModeTimings &a,
                                             const NvKmsKapiDisplayModeTimings &b) {
    // Mode IDs, panel dimensions and rounded refresh rates can differ for the same signal.
    return a.pixelClockHz == b.pixelClockHz &&
           a.hVisible == b.hVisible &&
           a.hSyncStart == b.hSyncStart &&
           a.hSyncEnd == b.hSyncEnd &&
           a.hTotal == b.hTotal &&
           a.hSkew == b.hSkew &&
           a.vVisible == b.vVisible &&
           a.vSyncStart == b.vSyncStart &&
           a.vSyncEnd == b.vSyncEnd &&
           a.vTotal == b.vTotal &&
           a.flags.hSyncPos == b.flags.hSyncPos &&
           a.flags.hSyncNeg == b.flags.hSyncNeg &&
           a.flags.vSyncPos == b.flags.vSyncPos &&
           a.flags.vSyncNeg == b.flags.vSyncNeg &&
           a.flags.interlaced == b.flags.interlaced &&
           a.flags.doubleScan == b.flags.doubleScan;
}

const NVDisplayModeEntry *NVDisplayModeCatalog::startupMode(const IOTimingInformation &timing,
                                                            const NVDisplayModeEntry *initial) const {
    if (!initial || !initial->hasKapiMode || !(timing.flags & kIODetailedTimingValid)) {
        return nullptr;
    }
    // Keep the boot aperture intact. A saved mode ID is local to the previous enumeration.
    const auto &dt = timing.detailedInfo.v2;
    if (dt.horizontalActive != initial->width ||
        dt.verticalActive != initial->height ||
        dt.horizontalScaled ||
        dt.verticalScaled ||
        dt.horizontalScaledInset ||
        dt.verticalScaledInset ||
        dt.scalerFlags) {
        return nullptr;
    }
    NVDisplayModeEntry saved {};
    if (!decodeTiming(dt, saved, nullptr) || sameSignalTimings(initial->kapiMode.timings, saved.kapiMode.timings)) {
        return nullptr;
    }
    for (uint32_t i = 0; i < _count; ++i) {
        const auto &mode = _standard[i];
        if (mode.hasKapiMode && sameSignalTimings(mode.kapiMode.timings, saved.kapiMode.timings)) {
            return &mode;
        }
    }
    return nullptr;
}

NVDisplayModeRef NVDisplayModeCatalog::find(IODisplayModeID id) const {
    if (id > 0 && static_cast<uint32_t>(id) <= _count && _standard[id - 1].modeId == id) {
        return {&_standard[id - 1], nullptr};
    }
    if (!_accelerated) {
        for (uint32_t i = 0; i < _count; ++i)
            if (_standard[i].modeId == id)
                return {&_standard[i], nullptr};
    }
    for (uint32_t i = 0; i < _detailedCount; ++i) {
        const auto &entry = _detailed[i];
        if (entry.mode.modeId == id) {
            return {&entry.mode, &entry.timing};
        }
    }
    return {};
}

IOReturn NVDisplayModeCatalog::copyModeIds(IODisplayModeID *allDisplayModes) const {
    if (!allDisplayModes) {
        return kIOReturnBadArgument;
    }
    if (_count == 0) {
        allDisplayModes[0] = kOfflineModeId;
    } else {
        for (uint32_t i = 0; i < _count; ++i) {
            allDisplayModes[i] = _standard[i].modeId;
        }
    }
    return kIOReturnSuccess;
}

void NVDisplayModeCatalog::describeDisplayMode(const NVDisplayModeEntry &mode, IODisplayModeInformation *info) const {
    memset(info, 0, sizeof(*info));
    info->nominalWidth = mode.width;
    info->nominalHeight = mode.height;
    info->refreshRate = mode.refreshHz16_16;
    info->maxDepthIndex = mode.hasKapiMode ? maxDepthIndex() : 0;
    info->flags = kDisplayModeValidFlag | kDisplayModeSafeFlag;
    if (mode.preferred) {
        info->flags |= kDisplayModeDefaultFlag | kDisplayModeNativeFlag;
    }
    if (mode.hasKapiMode && mode.kapiMode.timings.flags.interlaced) {
        info->flags |= kDisplayModeInterlacedFlag;
    }
    if (mode.compositorBacked()) {
        info->flags |= kDisplayModeAcceleratorBackedFlag;
    }
}

IOReturn NVDisplayModeCatalog::describeMode(IODisplayModeID displayMode,
                                            const NVDisplayModeEntry *m,
                                            IODisplayModeInformation *info) const {
    if (!info || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    if (displayMode == kOfflineModeId) {
        memset(info, 0, sizeof(*info));
        return kIOReturnSuccess;
    }
    if (!m) {
        return kIOReturnBadArgument;
    }
    describeDisplayMode(*m, info);
    return kIOReturnSuccess;
}

IOReturn NVDisplayModeCatalog::pixelInfo(IODisplayModeID displayMode,
                                         const NVDisplayModeEntry *m,
                                         IOIndex depth,
                                         IOPixelAperture aperture,
                                         IOPixelInformation *pixelInfo) const {
    if (!pixelInfo || depth < 0 || depth > maxDepthIndex() || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    if (aperture != kIOFBSystemAperture) {
        return kIOReturnUnsupportedMode;
    }
    memset(pixelInfo, 0, sizeof(*pixelInfo));
    uint32_t bppBytes = 4U;
    if (depth == 0) {
        pixelInfo->bitsPerPixel = 32;
        pixelInfo->pixelType = kIORGBDirectPixels;
        pixelInfo->componentCount = 3;
        pixelInfo->bitsPerComponent = 8;
        pixelInfo->componentMasks[0] = 0x00FF0000;
        pixelInfo->componentMasks[1] = 0x0000FF00;
        pixelInfo->componentMasks[2] = 0x000000FF;
        strlcpy(pixelInfo->pixelFormat, IO32BitDirectPixels, sizeof(pixelInfo->pixelFormat));
    } else if (depth == 1) {
        pixelInfo->bitsPerPixel = 32;
        pixelInfo->pixelType = kIORGBDirectPixels;
        pixelInfo->componentCount = 3;
        pixelInfo->bitsPerComponent = 10;
        pixelInfo->componentMasks[0] = 0x3FF00000;
        pixelInfo->componentMasks[1] = 0x000FFC00;
        pixelInfo->componentMasks[2] = 0x000003FF;
        strlcpy(pixelInfo->pixelFormat, kIO30BitDirectPixels, sizeof(pixelInfo->pixelFormat));
    } else {
        bppBytes = 8U;
        pixelInfo->bitsPerPixel = 64;
        pixelInfo->pixelType = 6; // kIORGBSignedFloatingPointPixels
        pixelInfo->componentCount = 3;
        pixelInfo->bitsPerComponent = 16;
        pixelInfo->componentMasks[0] = 0x0000FFFF;
        pixelInfo->componentMasks[3] = 0xFFFF0000;
        pixelInfo->componentMasks[5] = 0x0000FFFF;
        strlcpy(pixelInfo->pixelFormat, "-16FR16FG16FB16", sizeof(pixelInfo->pixelFormat));
    }

    if (displayMode == kOfflineModeId) {
        return kIOReturnSuccess;
    }
    if (!m) {
        return kIOReturnBadArgument;
    }
    if (!m->hasKapiMode && depth != 0) {
        return kIOReturnUnsupported;
    }
    pixelInfo->bytesPerRow = depth == 0 ? m->strideBytes : alignPitch256(m->width, bppBytes);
    pixelInfo->activeWidth = m->width;
    pixelInfo->activeHeight = m->height;
    return kIOReturnSuccess;
}

IOReturn NVDisplayModeCatalog::buildTimingInfo(
    IODisplayModeID displayMode, NVDisplayModeRef ref, uint16_t encoding, uint32_t bpc, IOTimingInformation *info) {
    if (!info || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    // The output can be embedded in a packed mode description.
    void *output = info;
    IOTimingInformation timing {};
    timing.appleTimingID = kIOTimingIDInvalid;
    if (displayMode == kOfflineModeId) {
        timing.appleTimingID = kIOTimingIDApple_0x0_0hz_Offline;
    } else if (ref.timing) {
        // IOGraphics persists this descriptor for the next mode lookup, including its color fields.
        timing.flags = kIODetailedTimingValid | kIOScalingInfoValid;
        timing.detailedInfo.v2 = *ref.timing;
    } else {
        const NVDisplayModeEntry *m = ref.mode;
        if (!m) {
            return kIOReturnBadArgument;
        }
        if (m->hasKapiMode) {
            const struct NvKmsKapiDisplayModeTimings &t = m->kapiMode.timings;
            timing.flags = kIODetailedTimingValid;
            auto &d = timing.detailedInfo.v2;
            d.pixelClock = t.pixelClockHz;
            d.minPixelClock = t.pixelClockHz;
            d.maxPixelClock = t.pixelClockHz;
            d.signalConfig = kIODigitalSignal;
            d.horizontalActive = t.hVisible;
            d.horizontalBlanking = (t.hTotal > t.hVisible) ? (t.hTotal - t.hVisible) : 0U;
            d.horizontalSyncOffset = (t.hSyncStart > t.hVisible) ? (t.hSyncStart - t.hVisible) : 0U;
            d.horizontalSyncPulseWidth = (t.hSyncEnd > t.hSyncStart) ? (t.hSyncEnd - t.hSyncStart) : 0U;
            d.horizontalSyncConfig = t.flags.hSyncPos ? kIOSyncPositivePolarity : 0U;
            d.verticalActive = t.vVisible;
            d.verticalBlanking = (t.vTotal > t.vVisible) ? (t.vTotal - t.vVisible) : 0U;
            d.verticalSyncOffset = (t.vSyncStart > t.vVisible) ? (t.vSyncStart - t.vVisible) : 0U;
            d.verticalSyncPulseWidth = (t.vSyncEnd > t.vSyncStart) ? (t.vSyncEnd - t.vSyncStart) : 0U;
            d.verticalSyncConfig = t.flags.vSyncPos ? kIOSyncPositivePolarity : 0U;
            d.pixelEncoding = encoding;
            d.bitsPerColorComponent = colorBpcToMask(bpc);
            d.colorimetry = linkColorimetry(encoding, d.verticalActive, false);
            // HDR belongs to the detailed descriptor, never to the preferred SDR catalog entry.
            d.dynamicRange = kIODynamicRangeSDR;
        }
    }
    memcpy(output, &timing, sizeof(timing));
    return kIOReturnSuccess;
}

static constexpr uint32_t kMaxVrrBlanking = 16384U;

static uint32_t maxBlankingExtension(const NVRMVrrRange &range, const NvKmsKapiDisplayModeTimings &t) {
    if (range.hdmi && (t.vVisible < 720U || t.refreshRate < 50000U)) {
        return 0;
    }
    const auto nominal = (t.refreshRate + 500ULL) / 1000U;
    uint32_t minimum = range.minimum;
    for (const auto &rate : range.rates) {
        if (rate.nominal && rate.nominal == nominal) {
            minimum = rate.minimum;
            break;
        }
    }
    if (!minimum || t.refreshRate < minimum * 1100U || (range.maximum && nominal > range.maximum)) {
        return 0;
    }
    uint64_t total = t.pixelClockHz / (static_cast<uint64_t>(t.hTotal) * minimum);
    if (total > t.vVisible + kMaxVrrBlanking) {
        total = t.vVisible + kMaxVrrBlanking;
    }
    if (total > 32767U) {
        total = 32767U;
    }
    return total > t.vTotal ? static_cast<uint32_t>(total - t.vTotal) : 0;
}

bool NVDisplayModeCatalog::decodeTiming(const IODetailedTimingInformationV2 &dt,
                                        NVDisplayModeEntry &mode,
                                        const NvKmsKapiDeviceResourcesInfo *resources,
                                        const NVRMOutputCaps &caps) const {
    const auto rotation = dt.scalerFlags & kIOScaleRotateFlags;
    if (!_accelerated && (rotation != kIOScaleRotate0 ||
                          dt.verticalBlankingExtension ||
                          (dt.dynamicRange && dt.dynamicRange != kIODynamicRangeSDR))) {
        return false;
    }
    if ((rotation != kIOScaleRotate0 &&
         rotation != kIOScaleRotate90 &&
         rotation != kIOScaleRotate180 &&
         rotation != kIOScaleRotate270) ||
        (dt.signalConfig & kIOInterlacedCEATiming) != 0U ||
        !dt.horizontalActive ||
        !dt.verticalActive ||
        !dt.pixelClock ||
        dt.pixelClock > UINT32_MAX ||
        static_cast<uint64_t>(dt.horizontalActive) + dt.horizontalBlanking > UINT16_MAX ||
        static_cast<uint64_t>(dt.verticalActive) + dt.verticalBlanking > UINT16_MAX ||
        dt.horizontalSyncOffset > dt.horizontalBlanking ||
        dt.horizontalSyncPulseWidth > dt.horizontalBlanking - dt.horizontalSyncOffset ||
        dt.verticalSyncOffset > dt.verticalBlanking ||
        dt.verticalSyncPulseWidth > dt.verticalBlanking - dt.verticalSyncOffset) {
        return false;
    }
    uint32_t logicalW = dt.horizontalScaled ? dt.horizontalScaled : dt.horizontalActive;
    uint32_t logicalH = dt.verticalScaled ? dt.verticalScaled : dt.verticalActive;
    // Only transpose an untransformed viewport. The wire timing always stays in panel coordinates.
    if ((rotation & kIOScaleSwapAxes) && logicalW == dt.horizontalActive && logicalH == dt.verticalActive) {
        logicalW = dt.verticalActive;
        logicalH = dt.horizontalActive;
    }
    if (logicalW > UINT16_MAX ||
        logicalH > UINT16_MAX ||
        (resources && ((resources->caps.maxWidthInPixels && logicalW > resources->caps.maxWidthInPixels) ||
                       (resources->caps.maxHeightInPixels && logicalH > resources->caps.maxHeightInPixels)))) {
        return false;
    }
    mode.viewport = NVRMDisplayViewport {};
    // Exact-aspect composition keeps the primary at wire size in both scaling directions.
    const bool composite = _accelerated &&
                           logicalW != dt.horizontalActive &&
                           logicalW * dt.verticalActive == logicalH * dt.horizontalActive &&
                           !dt.horizontalScaledInset &&
                           !dt.verticalScaledInset;
    if (!rotation &&
        !composite &&
        (logicalW != dt.horizontalActive ||
         logicalH != dt.verticalActive ||
         dt.horizontalScaledInset ||
         dt.verticalScaledInset)) {
        if (dt.horizontalScaledInset > (dt.horizontalActive - 1U) / 2U ||
            dt.verticalScaledInset > (dt.verticalActive - 1U) / 2U) {
            return false;
        }
        uint32_t w = dt.horizontalActive - 2U * dt.horizontalScaledInset;
        uint32_t h = dt.verticalActive - 2U * dt.verticalScaledInset;
        if (!(dt.scalerFlags & kIOScaleStretchToFit)) {
            if (w * logicalH > h * logicalW) {
                w = (h * logicalW + logicalH / 2U) / logicalH;
            } else {
                h = (w * logicalH + logicalW / 2U) / logicalW;
            }
        }
        if (!w || !h) {
            return false;
        }
        mode.viewport.input = NvKmsSize {static_cast<NvU16>(logicalW), static_cast<NvU16>(logicalH)};
        mode.viewport.output = NvKmsRect {static_cast<NvU16>((dt.horizontalActive - w) / 2U),
                                          static_cast<NvU16>((dt.verticalActive - h) / 2U),
                                          static_cast<NvU16>(w),
                                          static_cast<NvU16>(h)};
    }
    mode.rotation = static_cast<uint8_t>(rotation);
    mode.width = logicalW;
    mode.height = logicalH;
    mode.strideBytes = alignPitch256(logicalW, 4U);
    mode.preferred = false;
    mode.hasKapiMode = true;

    struct NvKmsKapiDisplayModeTimings &t = mode.kapiMode.timings;
    t.pixelClockHz = static_cast<NvU32>(dt.pixelClock);
    t.hVisible = dt.horizontalActive;
    t.hSyncStart = dt.horizontalActive + dt.horizontalSyncOffset;
    t.hSyncEnd = t.hSyncStart + dt.horizontalSyncPulseWidth;
    t.hTotal = dt.horizontalActive + dt.horizontalBlanking;
    t.vVisible = dt.verticalActive;
    if (!_accelerated && cpuFrameBytes(mode) > _cpuFrameLimit)
        return false;
    t.vSyncStart = dt.verticalActive + dt.verticalSyncOffset;
    t.vSyncEnd = t.vSyncStart + dt.verticalSyncPulseWidth;
    t.vTotal = dt.verticalActive + dt.verticalBlanking;
    const uint64_t totalPx = static_cast<uint64_t>(t.hTotal) * static_cast<uint64_t>(t.vTotal);
    const uint64_t refresh = (dt.pixelClock << 16) / totalPx;
    if (refresh > UINT32_MAX) {
        return false;
    }
    t.refreshRate = static_cast<NvU32>((dt.pixelClock * 1000ULL) / totalPx);
    mode.hdr10 = dt.dynamicRange == kIODynamicRangeHDR10;
    if (mode.hdr10 && !caps.hdrDepths) {
        return false;
    }
    if (dt.verticalBlankingExtension) {
        if (dt.verticalBlankingExtension > maxBlankingExtension(caps.vrr, t)) {
            return false;
        }
        mode.vrrMaxStretch =
            dt.__reservedB[0] ? dt.__reservedB[0] : static_cast<uint16_t>(dt.verticalBlankingExtension);
    }
    mode.refreshHz16_16 = static_cast<uint32_t>(refresh);
    if ((dt.horizontalSyncConfig & kIOSyncPositivePolarity) != 0U) {
        t.flags.hSyncPos = 1;
    } else {
        t.flags.hSyncNeg = 1;
    }
    if ((dt.verticalSyncConfig & kIOSyncPositivePolarity) != 0U) {
        t.flags.vSyncPos = 1;
    } else {
        t.flags.vSyncNeg = 1;
    }
    return true;
}

static bool validateWireMode(NVRMOpenAdapter *adapter,
                             NvKmsKapiDevice *dev,
                             NvKmsKapiDisplay display,
                             NVDisplayModeEntry &mode,
                             const NVRMOutputCaps &caps) {
    if (mode.hdr10) {
        NVDisplayOutput output;
        output.update(caps);
        return output.choose(dev, display, mode.kapiMode.timings, true).bpc != 0U;
    }
    return adapter->nvkmsKapiTable.validateDisplayMode(dev, display, &mode.kapiMode);
}

IOReturn NVDisplayModeCatalog::validateTiming(NVRMOpenAdapter *adapter,
                                              NvKmsKapiDevice *dev,
                                              NvKmsKapiDisplay display,
                                              void *description,
                                              IOByteCount descripSize,
                                              const NVRMOutputCaps &caps) const {
    if (description == nullptr) {
        return kIOReturnBadArgument;
    }
    const void *timing = description;
    if (descripSize == sizeof(IOFBDisplayModeDescription)) {
        timing = static_cast<const uint8_t *>(description) +
                 offsetof(IOFBDisplayModeDescription, timingInfo.detailedInfo.v2);
    } else if (descripSize != sizeof(IODetailedTimingInformationV2)) {
        return kIOReturnBadArgument;
    }

    // A packed display mode can place the 64-bit timing fields at a four-byte boundary.
    IODetailedTimingInformationV2 dt;
    memcpy(&dt, timing, sizeof(dt));
    if (!adapter || !dev || !display || !adapter->nvkmsKapiTable.validateDisplayMode) {
        return kIOReturnUnsupportedMode;
    }
    NVDisplayModeEntry mode {};
    if (!decodeTiming(dt, mode, adapter->nvkmsResInfo, caps)) {
        return kIOReturnUnsupportedMode;
    }
    if (!validateWireMode(adapter, dev, display, mode, caps)) {
        return kIOReturnUnsupportedMode;
    }
    if (descripSize == sizeof(IOFBDisplayModeDescription)) {
        IODisplayModeInformation info {};
        describeDisplayMode(mode, &info);
        memcpy(static_cast<uint8_t *>(description) + offsetof(IOFBDisplayModeDescription, info), &info, sizeof(info));
    }
    return kIOReturnSuccess;
}

IOReturn NVDisplayModeCatalog::replaceDetailed(OSArray *array,
                                               const NvKmsKapiDeviceResourcesInfo *resources,
                                               const NVRMOutputCaps &caps) {
    const unsigned int count = array ? array->getCount() : 0;
    const uint32_t needed = count < kMaxDetailedModes ? count : kMaxDetailedModes;
    if (needed > _detailedCapacity) {
        uint32_t capacity = 256;
        while (capacity < needed) {
            capacity *= 2;
        }
        auto *entries = static_cast<NVDetailedModeEntry *>(IOMalloc(sizeof(*_detailed) * capacity));
        if (!entries) {
            return kIOReturnNoMemory;
        }
        if (_detailed) {
            IOFree(_detailed, sizeof(*_detailed) * _detailedCapacity);
        }
        _detailed = entries;
        _detailedCapacity = capacity;
    }
    clearDetailed();
    for (unsigned int i = 0; i < count && _detailedCount < needed; ++i) {
        OSData *data = OSDynamicCast(OSData, array->getObject(i));
        if (data == nullptr || data->getLength() < sizeof(IODetailedTimingInformationV2)) {
            continue;
        }
        const void *bytes = data->getBytesNoCopy();
        if (bytes == nullptr) {
            continue;
        }
        NVDetailedModeEntry &dst = _detailed[_detailedCount];
        memset(&dst, 0, sizeof(dst));
        memcpy(&dst.timing, bytes, sizeof(IODetailedTimingInformationV2));

        const IODetailedTimingInformationV2 &dt = dst.timing;
        // IOGraphicsFamily stores detailedTimingModeID in the public header's __reservedA[0].
        const auto modeId = static_cast<IODisplayModeID>(dt.__reservedA[0]);
        if (modeId == 0 || modeId == -1 || modeId == kOfflineModeId || !decodeTiming(dt, dst.mode, resources, caps)) {
            continue;
        }
        dst.mode.modeId = modeId;
        ++_detailedCount;
    }
    return kIOReturnSuccess;
}

void NVDisplayModeCatalog::publishLimits(IOService *provider,
                                         const NvKmsKapiDeviceResourcesInfo *resources,
                                         bool vrr,
                                         bool hdr) const {
    const uint32_t maxW =
        (resources != nullptr && resources->caps.maxWidthInPixels > 0U) ? resources->caps.maxWidthInPixels : 7680U;
    const uint32_t maxH =
        (resources != nullptr && resources->caps.maxHeightInPixels > 0U) ? resources->caps.maxHeightInPixels : 4320U;

    IODisplayTimingRange range {};
    range.version = kIOTimingRangeV1;
    range.minPixelClock = 40000ULL;
    range.maxPixelClock = UINT32_MAX;
    range.maxPixelError = 1000000U;
    constexpr uint32_t kRangeSupportsVRR = 0x10U;
    const auto maxBlank = vrr ? kMaxVrrBlanking : 1024U;
    range.supportedSyncFlags = kIORangeSupportsSeparateSyncs | (vrr ? kRangeSupportsVRR : 0U);
    range.supportedSignalLevels = 0;
    range.supportedSignalConfigs = 0;
    range.minFrameRate = 10U;
    range.maxFrameRate = 500U;
    range.minLineRate = 10000U;
    range.maxHorizontalTotal = maxW + 4096U;
    range.maxVerticalTotal = maxH + maxBlank;
    range.maxLineRate = range.maxVerticalTotal * range.maxFrameRate;
    range.charSizeHorizontalActive = 1U;
    range.charSizeHorizontalBlanking = 1U;
    range.charSizeHorizontalSyncOffset = 1U;
    range.charSizeHorizontalSyncPulse = 1U;
    range.charSizeVerticalActive = 1U;
    range.charSizeVerticalBlanking = 1U;
    range.charSizeVerticalSyncOffset = 1U;
    range.charSizeVerticalSyncPulse = 1U;
    range.charSizeHorizontalBorderLeft = 1U;
    range.charSizeHorizontalBorderRight = 1U;
    range.charSizeVerticalBorderTop = 1U;
    range.charSizeVerticalBorderBottom = 1U;
    range.charSizeHorizontalTotal = 1U;
    range.charSizeVerticalTotal = 1U;
    range.minHorizontalActiveClocks = 320U;
    range.maxHorizontalActiveClocks = maxW;
    range.minHorizontalBlankingClocks = 8U;
    range.maxHorizontalBlankingClocks = 4096U;
    range.minHorizontalSyncOffsetClocks = 1U;
    range.maxHorizontalSyncOffsetClocks = 1024U;
    range.minHorizontalPulseWidthClocks = 1U;
    range.maxHorizontalPulseWidthClocks = 1024U;
    range.minVerticalActiveClocks = 200U;
    range.maxVerticalActiveClocks = maxH;
    range.minVerticalBlankingClocks = 1U;
    range.maxVerticalBlankingClocks = maxBlank;
    range.minVerticalSyncOffsetClocks = 1U;
    range.maxVerticalSyncOffsetClocks = 256U;
    range.minVerticalPulseWidthClocks = 1U;
    range.maxVerticalPulseWidthClocks = 256U;
    range.maxNumLinks = 1U;
    range.minLink0PixelClock = static_cast<UInt32>(range.minPixelClock / 1000ULL);
    range.maxLink0PixelClock = static_cast<UInt32>(range.maxPixelClock / 1000ULL);
    range.minLink1PixelClock = range.minLink0PixelClock;
    range.maxLink1PixelClock = range.maxLink0PixelClock;
    range.supportedPixelEncoding = kIORangePixelEncodingRGB444 |
                                   kIORangePixelEncodingYCbCr444 |
                                   kIORangePixelEncodingYCbCr422 |
                                   kIORangePixelEncodingYCbCr420;
    range.supportedBitsPerColorComponent =
        kIORangeBitsPerColorComponent8 | kIORangeBitsPerColorComponent10 | kIORangeBitsPerColorComponent12;
    range.supportedColorimetryModes = kIORangeColorimetryNativeRGB |
                                      kIORangeColorimetrysRGB |
                                      kIORangeColorimetryDCIP3 |
                                      kIORangeColorimetryBT601 |
                                      kIORangeColorimetryBT709 |
                                      kIORangeColorimetryBT2020 |
                                      (hdr ? kIORangeColorimetryBT2100 : 0U);
    range.supportedDynamicRangeModes = kIORangeDynamicRangeSDR | (hdr ? kIORangeDynamicRangeHDR10 : 0U);
    if (!provider->setProperty(kIOFBTimingRangeKey, &range, sizeof(range))) {
        provider->removeProperty(kIOFBTimingRangeKey);
    }

    IODisplayScalerInformation scaler {};
    scaler.scalerFeatures = kIOScaleCanUpSamplePixels | kIOScaleCanDownSamplePixels | kIOScaleCanSupportInset;
    constexpr uint32_t kSetTransform = 0x400U;
    const bool rotate = _accelerated && resources && resources->numHeads;
    if (!provider->setProperty(kIOFBProbeOptionsKey, rotate ? kSetTransform : 0U, 32)) {
        provider->removeProperty(kIOFBProbeOptionsKey);
    }
    if (rotate) {
        scaler.scalerFeatures |= kIOScaleCanRotate;
    }
    scaler.maxHorizontalPixels = maxW;
    scaler.maxVerticalPixels = maxH;
    if (!provider->setProperty(kIOFBScalerInfoKey, &scaler, sizeof(scaler))) {
        provider->removeProperty(kIOFBScalerInfoKey);
    }
}
