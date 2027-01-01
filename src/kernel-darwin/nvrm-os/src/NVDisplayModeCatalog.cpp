//
// NVDisplayModeCatalog.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <kern/thread.h>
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
    // Reserve the previous catalog here so a refresh never needs a fallible allocation under the gate.
    _standard = static_cast<NVDisplayModeEntry *>(IOMallocZero(2 * sizeof(StandardModes)));
    if (!_standard)
        return false;
    _advertised = static_cast<AdvertisedSnapshot *>(IOMallocZero(sizeof(*_advertised) * kMaxAdvertisedSnapshots));
    if (!_advertised) {
        destroy();
        return false;
    }
    return true;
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
        IOFree(_standard, 2 * sizeof(StandardModes));
        _standard = nullptr;
    }
    if (_advertised) {
        IOFree(_advertised, sizeof(*_advertised) * kMaxAdvertisedSnapshots);
        _advertised = nullptr;
    }
    _advertisedSeq = 0;
    if (_detailed) {
        IOFree(_detailed, sizeof(*_detailed) * _detailedCapacity);
        _detailedCapacity = 0;
        _detailed = nullptr;
    }
    _count = 0;
    clearDetailed();
}

bool NVDisplayModeCatalog::collectStandard(const NvKmsKapiFunctionsTable &kapi,
                                           NvKmsKapiDevice *dev,
                                           NvKmsKapiDisplay display,
                                           StandardModes &modes,
                                           uint32_t &outCount) {
    outCount = 0;
    if (!kapi.getDisplayMode) {
        return false;
    }
    uint32_t count = 0;
    for (NvU32 index = 0; count < kMaxDisplayModes; ++index) {
        auto &entry = modes[count];
        entry = NVDisplayModeEntry {};
        NvBool valid = NV_FALSE;
        NvBool preferred = NV_FALSE;
        const int more = kapi.getDisplayMode(dev, display, index, &entry.kapiMode, &valid, &preferred);
        if (more < 0) {
            return false;
        }
        const auto &t = entry.kapiMode.timings;
        if (valid && t.hVisible && t.vVisible) {
            entry.ctaVic = NVRMOpenRegistry::nvkmsLookupCtaVic(dev, display, t);
            entry.needs420 = NVRMOpenRegistry::nvkmsNeeds420(dev, display, t, true);
            uint32_t i = 0;
            while (i < count && !sameSignalTimings(modes[i].kapiMode.timings, t))
                ++i;
            if (i < count) {
                auto &existing = modes[i];
                existing.preferred |= preferred != NV_FALSE;
                existing.needs420 |= entry.needs420;
                if (!existing.ctaVic)
                    existing.ctaVic = entry.ctaVic;
            } else {
                ++count;
                entry.width = t.hVisible;
                entry.height = t.vVisible;
                entry.refreshHz16_16 = static_cast<uint32_t>((static_cast<uint64_t>(t.refreshRate) << 16) / 1000ULL);
                entry.strideBytes = alignPitch256(entry.width, 4U);
                entry.hasKapiMode = true;
                entry.preferred = preferred != NV_FALSE;
            }
        }
        if (more == 0) {
            break;
        }
    }
    outCount = count;
    return true;
}

static uint64_t cpuFrameBytes(const NVDisplayModeEntry &mode) {
    const auto logical = static_cast<uint64_t>(mode.strideBytes) * mode.height;
    const auto bytes = scanoutCapacity(mode.scanoutWidth(), mode.scanoutHeight(), sizeof(uint32_t), logical);
    constexpr uint64_t kMask = NV_VASPACE_BIG_PAGE_SIZE_64K - 1;
    return (bytes + kMask) & ~kMask;
}

bool NVDisplayModeCatalog::replaceStandard(const NVDisplayModeEntry *modes, uint32_t count) {
    const auto previousCount = _count;
    auto *previous = _standard + kMaxDisplayModes;
    memcpy(previous, _standard, sizeof(*previous) * previousCount);
    _count = count < kMaxDisplayModes ? count : kMaxDisplayModes;
    for (uint32_t i = 0; i < _count; ++i)
        _standard[i] = modes[i];
    if (!_accelerated)
        filterCpuModes();

    bool changed = _count != previousCount;
    for (uint32_t i = 0; i < _count; ++i) {
        auto &entry = _standard[i];
        entry.modeId = 0;
        for (uint32_t j = 0; j < previousCount; ++j) {
            const auto &old = previous[j];
            if (sameSignalTimings(old.kapiMode.timings, entry.kapiMode.timings)) {
                entry.modeId = old.modeId;
                changed |= entry.preferred != old.preferred;
                break;
            }
        }
        if (!entry.modeId)
            changed = true;
    }
    for (uint32_t i = 0; i < _count; ++i) {
        auto &entry = _standard[i];
        while (!entry.modeId) {
            const auto id = _nextStandardModeId;
            _nextStandardModeId = id == INT32_MAX ? 1 : id + 1;
            if (id != kOfflineModeId && !find(id).mode)
                entry.modeId = id;
        }
    }
    return changed;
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

static bool sameSignalGeometry(const NvKmsKapiDisplayModeTimings &a, const NvKmsKapiDisplayModeTimings &b) {
    return a.hVisible == b.hVisible &&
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

bool NVDisplayModeCatalog::sameSignalTimings(const NvKmsKapiDisplayModeTimings &a,
                                             const NvKmsKapiDisplayModeTimings &b) {
    // IDs, panel dimensions and rounded refresh rates can differ for the same signal.
    return a.pixelClockHz == b.pixelClockHz && sameSignalGeometry(a, b);
}

const NVDisplayModeEntry *NVDisplayModeCatalog::findStandardBySignal(const NvKmsKapiDisplayModeTimings &timings) const {
    for (uint32_t i = 0; i < _count; ++i) {
        const auto &entry = _standard[i];
        if (entry.hasKapiMode && sameSignalTimings(entry.kapiMode.timings, timings))
            return &entry;
    }
    return nullptr;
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
    if (!resolveTiming(dt, saved, nullptr, {}, 0) ||
        sameSignalTimings(initial->kapiMode.timings, saved.kapiMode.timings)) {
        return nullptr;
    }
    return findStandardBySignal(saved.kapiMode.timings);
}

NVDisplayModeRef NVDisplayModeCatalog::find(IODisplayModeID id) const {
    for (uint32_t i = 0; i < _count; ++i)
        if (_standard[i].modeId == id)
            return {&_standard[i], nullptr};
    for (uint32_t i = 0; i < _detailedCount; ++i) {
        const auto &entry = _detailed[i];
        if (entry.mode.modeId == id) {
            return {&entry.mode, &entry.timing};
        }
    }
    return {};
}

uint32_t NVDisplayModeCatalog::snapshotModeIds(bool internal) {
    const void *owner = current_thread();
    auto *selected = _advertised;
    for (uint32_t i = 0; i < kMaxAdvertisedSnapshots; ++i) {
        auto &slot = _advertised[i];
        if (slot.owner == owner) {
            selected = &slot;
            break;
        }
        if (!slot.count || (selected->count && slot.generation < selected->generation))
            selected = &slot;
    }
    const auto count = modeIdCount(internal);
    copyModeIds(selected->ids, count, internal);
    selected->owner = owner;
    selected->count = count;
    selected->generation = ++_advertisedSeq;
    return count;
}

IOReturn NVDisplayModeCatalog::copyAdvertisedModeIds(IODisplayModeID *ids) {
    if (!ids)
        return kIOReturnBadArgument;
    const void *owner = current_thread();
    for (uint32_t i = 0; i < kMaxAdvertisedSnapshots; ++i) {
        auto &slot = _advertised[i];
        if (slot.owner != owner || !slot.count)
            continue;
        memcpy(ids, slot.ids, sizeof(*ids) * slot.count);
        slot.owner = nullptr;
        slot.count = 0;
        return kIOReturnSuccess;
    }
    return kIOReturnNotReady;
}

IOReturn NVDisplayModeCatalog::copyModeIds(IODisplayModeID *ids, uint32_t capacity, bool internal) const {
    if (!ids)
        return kIOReturnBadArgument;
    const auto required = modeIdCount(internal);
    if (capacity < required)
        return kIOReturnNoSpace;
    for (uint32_t i = 0; i < _count; ++i)
        ids[i] = _standard[i].modeId;
    if (required > _count)
        ids[_count] = kOfflineModeId;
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

static NVDisplayClassLimits timingLimits(uint32_t displayClass) {
    const auto limits = NVDisplayClassLimits::forClass(displayClass);
    return limits.maxRasterTotal ? limits : NVDisplayClassLimits::forClass(NVC570_DISPLAY);
}

static constexpr uint32_t kMaxVrrBlanking = 16384U;

static uint32_t maxBlankingExtension(const NVRMVrrRange &range,
                                     const NvKmsKapiDisplayModeTimings &t,
                                     uint32_t maxTotal) {
    if (range.hdmi && (t.vVisible < 720U || t.refreshRate < 50000U)) {
        return 0;
    }
    const auto nominal = range.hdmi ? (t.refreshRate + 500ULL) / 1000U : t.refreshRate / 1000U;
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
    if (total > maxTotal) {
        total = maxTotal;
    }
    return total > t.vTotal ? static_cast<uint32_t>(total - t.vTotal) : 0;
}

static bool applyVrrStretch(const IODetailedTimingInformationV2 &dt,
                            NVDisplayModeEntry &mode,
                            const NVRMVrrRange &range,
                            uint32_t maxTotal) {
    const uint32_t stretch = dt.__reservedB[0] ? dt.__reservedB[0] : dt.verticalBlankingExtension;
    if (!stretch)
        return true;
    const auto maxExt = maxBlankingExtension(range, mode.kapiMode.timings, maxTotal);
    if (dt.verticalBlankingExtension > maxExt || stretch > maxExt || stretch > UINT16_MAX)
        return false;
    mode.vrrMaxStretch = static_cast<uint16_t>(stretch);
    return true;
}

bool NVDisplayModeCatalog::decodeTiming(const IODetailedTimingInformationV2 &dt,
                                        NVDisplayModeEntry &mode,
                                        const NvKmsKapiDeviceResourcesInfo *resources,
                                        const NVRMOutputCaps &caps) const {
    mode = NVDisplayModeEntry {};
    const auto rotation = dt.scalerFlags & kIOScaleRotateFlags;
    const bool hdr = dt.dynamicRange == kIODynamicRangeHDR10;
    if ((dt.dynamicRange && dt.dynamicRange != kIODynamicRangeSDR && !hdr) ||
        (hdr && !caps.hdrDepths) ||
        (!_accelerated && (rotation != kIOScaleRotate0 || dt.verticalBlankingExtension || dt.__reservedB[0] || hdr))) {
        return false;
    }
    if ((rotation != kIOScaleRotate0 &&
         rotation != kIOScaleRotate90 &&
         rotation != kIOScaleRotate180 &&
         rotation != kIOScaleRotate270) ||
        (dt.signalConfig & kIOInterlacedCEATiming) != 0U ||
        !dt.horizontalActive ||
        !dt.verticalActive ||
        !dt.horizontalSyncPulseWidth ||
        !dt.verticalSyncPulseWidth ||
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
    mode.hdr10 = hdr;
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
    return applyVrrStretch(dt, mode, caps.vrr, UINT16_MAX);
}

static uint64_t ctaDescriptorClock(const NVDisplayModeEntry &entry) {
    // CoreDisplay encodes these clocks directly, including the one-Hz offsets.
    switch (entry.ctaVic) {
    case 1:
        return 25174999ULL;
    case 2:
    case 3:
        return 27000000ULL;
    case 48:
    case 49:
        return 54000000ULL;
    case 56:
    case 57:
        return 108108001ULL;
    case 60:
        return 59400001ULL;
    default:
        const auto &t = entry.kapiMode.timings;
        return ((t.refreshRate + 500ULL) / 1000U) * t.hTotal * t.vTotal;
    }
}

static bool rasterFits(
    const NVDisplayClassLimits &limits, uint32_t visible, uint32_t start, uint32_t end, uint32_t total) {
    // EVO counts from sync start and encodes the last pixel or line of each interval.
    const auto blankEnd = total - start;
    return total <= limits.maxRasterTotal &&
           end - start - 1U <= limits.maxSyncBlankEnd &&
           blankEnd - 1U <= limits.maxSyncBlankEnd &&
           visible + blankEnd - 1U <= limits.maxSyncBlankEnd;
}

#ifdef DEBUG
static void logTimingRejection(const char *reason,
                               const IODetailedTimingInformationV2 &dt,
                               const NVDisplayModeEntry &mode) {
    NVRM_DBG("timing %ux%u@%llu hdr10=%u wire=%u rejected (%s)",
             dt.horizontalActive,
             dt.verticalActive,
             dt.pixelClock,
             dt.dynamicRange == kIODynamicRangeHDR10,
             mode.kapiMode.timings.pixelClockHz,
             reason);
}
#endif

bool NVDisplayModeCatalog::resolveTiming(const IODetailedTimingInformationV2 &dt,
                                         NVDisplayModeEntry &mode,
                                         const NvKmsKapiDeviceResourcesInfo *resources,
                                         const NVRMOutputCaps &caps,
                                         uint32_t displayClass) const {
    if (!decodeTiming(dt, mode, resources, caps)) {
#ifdef DEBUG
        logTimingRejection("decode", dt, mode);
#endif
        return false;
    }
    const auto &t = mode.kapiMode.timings;
    const NVDisplayModeEntry *match = nullptr;
    bool ambiguous = false;
    for (uint32_t i = 0; i < _count; ++i) {
        const auto &entry = _standard[i];
        const auto &wire = entry.kapiMode.timings;
        if (sameSignalTimings(wire, t)) {
            match = &entry;
            ambiguous = false;
            break;
        }
        if (entry.ctaVic && sameSignalGeometry(wire, t) && ctaDescriptorClock(entry) == t.pixelClockHz) {
            ambiguous = match != nullptr;
            match = &entry;
        }
    }
    if (ambiguous) {
#ifdef DEBUG
        logTimingRejection("ambiguous CTA", dt, mode);
#endif
        return false;
    }
    if (match) {
        mode.kapiMode = match->kapiMode;
        mode.ctaVic = match->ctaVic;
        mode.needs420 = match->needs420;
        mode.refreshHz16_16 = match->refreshHz16_16;
    }
    const auto limits = timingLimits(displayClass);
    if (!rasterFits(limits, t.hVisible, t.hSyncStart, t.hSyncEnd, t.hTotal) ||
        !rasterFits(limits, t.vVisible, t.vSyncStart, t.vSyncEnd, t.vTotal)) {
#ifdef DEBUG
        logTimingRejection("raster", dt, mode);
#endif
        return false;
    }
    // A CTA alias can resolve to a slower wire clock than the descriptor requested.
    if (!applyVrrStretch(dt, mode, caps.vrr, limits.maxRasterTotal)) {
#ifdef DEBUG
        logTimingRejection("VRR", dt, mode);
#endif
        return false;
    }
    return true;
}

struct NVWireValidationCache {
    struct Entry {
        NvKmsKapiDisplayModeTimings wire;
        bool hdr;
        bool accepted;
    };
    static constexpr uint32_t kCapacity = 256;
    Entry *entries = static_cast<Entry *>(IOMallocZero(sizeof(Entry) * kCapacity));
    uint32_t count = 0;

    ~NVWireValidationCache() {
        if (entries)
            IOFree(entries, sizeof(Entry) * kCapacity);
    }
};

static bool validateWireMode(const NVDisplayModeCatalog &catalog,
                             NVRMOpenAdapter *adapter,
                             NvKmsKapiDevice *dev,
                             NvKmsKapiDisplay display,
                             NVDetailedModeEntry &entry,
                             const NVDisplayOutput &output,
                             uint32_t displayClass,
                             bool hdrOverride,
                             NVWireValidationCache *cache = nullptr) {
    auto &mode = entry.mode;
    if (!catalog.resolveTiming(entry.timing, mode, adapter->nvkmsResInfo, output.caps(), displayClass))
        return false;
    const bool hdr = mode.hdr10 || hdrOverride;
    const auto &wire = mode.kapiMode.timings;
    if (cache) {
        for (uint32_t i = 0; i < cache->count; ++i) {
            const auto &cached = cache->entries[i];
            if (cached.hdr == hdr && NVDisplayModeCatalog::sameSignalTimings(cached.wire, wire))
                return cached.accepted;
        }
    }
    const auto choice = output.choose(dev, display, wire, hdr);
    // Explicit choices have already passed wire validation. Automatic SDR delegates link selection to KAPI.
    const auto validate = adapter->nvkmsKapiTable.validateDisplayMode;
    const bool valid = choice.valid && (choice.format != NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN ||
                                        (!hdr && validate && validate(dev, display, &mode.kapiMode)));
    if (cache && cache->entries && cache->count < NVWireValidationCache::kCapacity) {
        auto &cached = cache->entries[cache->count++];
        cached.wire = wire;
        cached.hdr = hdr;
        cached.accepted = valid;
    }
#ifdef DEBUG
    if (!valid)
        logTimingRejection(hdrOverride ? "wire HDR override" : "wire", entry.timing, mode);
#endif
    return valid;
}

IOReturn NVDisplayModeCatalog::validateTiming(NVRMOpenAdapter *adapter,
                                              NvKmsKapiDevice *dev,
                                              NvKmsKapiDisplay display,
                                              void *description,
                                              IOByteCount descripSize,
                                              const NVDisplayOutput &output,
                                              uint32_t displayClass,
                                              bool hdrOverride) const {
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

    if (!adapter || !dev || !display)
        return kIOReturnUnsupportedMode;
    // A packed display mode can place the 64-bit timing fields at a four-byte boundary.
    NVDetailedModeEntry entry;
    memcpy(&entry.timing, timing, sizeof(entry.timing));
    if (!validateWireMode(*this, adapter, dev, display, entry, output, displayClass, hdrOverride))
        return kIOReturnUnsupportedMode;
    if (descripSize == sizeof(IOFBDisplayModeDescription)) {
        IODisplayModeInformation info {};
        describeDisplayMode(entry.mode, &info);
        memcpy(static_cast<uint8_t *>(description) + offsetof(IOFBDisplayModeDescription, info), &info, sizeof(info));
    }
    return kIOReturnSuccess;
}

NVDisplayModeCatalog::DetailedStage::~DetailedStage() {
    if (entries)
        IOFree(entries, sizeof(*entries) * capacity);
    OSSafeReleaseNULL(accepted);
}

IOReturn NVDisplayModeCatalog::prepareDetailed(NVRMOpenAdapter *adapter,
                                               NvKmsKapiDevice *dev,
                                               NvKmsKapiDisplay display,
                                               OSArray *array,
                                               const NVDisplayOutput &output,
                                               uint32_t displayClass,
                                               bool hdrOverride,
                                               DetailedStage &stage) const {
    const auto count = array ? array->getCount() : 0U;
    if (!count)
        return kIOReturnSuccess;
    if (!adapter || !dev || !display)
        return kIOReturnNotReady;

    stage.capacity = count < kMaxDetailedModes ? count : kMaxDetailedModes;
    stage.entries = static_cast<NVDetailedModeEntry *>(IOMalloc(sizeof(*stage.entries) * stage.capacity));
    stage.accepted = OSArray::withCapacity(stage.capacity);
    if (!stage.entries || !stage.accepted)
        return kIOReturnNoMemory;

    // The display and output policy are fixed only for this transaction.
    NVWireValidationCache cache;
    for (uint32_t i = 0; i < count; ++i) {
        auto *data = OSDynamicCast(OSData, array->getObject(i));
        if (!data || data->getLength() != sizeof(IODetailedTimingInformationV2))
            continue;
        const void *bytes = data->getBytesNoCopy();
        if (!bytes)
            continue;
        NVDetailedModeEntry candidate;
        auto &dt = candidate.timing;
        memcpy(&dt, bytes, sizeof(dt));
        // IOGraphics stores detailedTimingModeID in the public header's __reservedA[0].
        const auto id = static_cast<IODisplayModeID>(dt.__reservedA[0]);
        if (!id || id == -1 || id == kOfflineModeId)
            continue;
        bool duplicate = false;
        for (uint32_t j = 0; j < _count && !duplicate; ++j)
            duplicate = _standard[j].modeId == id;
        for (uint32_t j = 0; j < stage.count && !duplicate; ++j)
            duplicate = stage.entries[j].mode.modeId == id;
        if (duplicate ||
            !validateWireMode(*this, adapter, dev, display, candidate, output, displayClass, hdrOverride, &cache))
            continue;
        if (stage.count == kMaxDetailedModes) {
#ifdef DEBUG
            NVRM_DBG("detailed timings exceed %u accepted modes", stage.count);
#endif
            return kIOReturnNoSpace;
        }
        if (!stage.accepted->setObject(data))
            return kIOReturnNoMemory;
        candidate.mode.modeId = id;
        stage.entries[stage.count++] = candidate;
    }
#ifdef DEBUG
    if (stage.count != count)
        NVRM_DBG("detailed timings accepted=%u rejected=%u", stage.count, count - stage.count);
#endif
    return kIOReturnSuccess;
}

void NVDisplayModeCatalog::commitDetailed(DetailedStage &stage) {
    if (_detailed)
        IOFree(_detailed, sizeof(*_detailed) * _detailedCapacity);
    _detailed = stage.entries;
    _detailedCount = stage.count;
    _detailedCapacity = stage.capacity;
    stage.entries = nullptr;
    stage.count = stage.capacity = 0;
}

void NVDisplayModeCatalog::publishLimits(IOService *provider,
                                         const NvKmsKapiDeviceResourcesInfo *resources,
                                         const NVRMOutputCaps &caps,
                                         uint32_t displayClass,
                                         bool vrr) const {
    const auto limits = timingLimits(displayClass);
    const auto maxW =
        resources && resources->caps.maxWidthInPixels && resources->caps.maxWidthInPixels < limits.maxViewport
            ? resources->caps.maxWidthInPixels
            : limits.maxViewport;
    const auto maxH =
        resources && resources->caps.maxHeightInPixels && resources->caps.maxHeightInPixels < limits.maxViewport
            ? resources->caps.maxHeightInPixels
            : limits.maxViewport;

    IODisplayTimingRange range {};
    range.version = kIOTimingRangeV1;
    range.minPixelClock = 40000ULL;
    range.maxPixelClock = UINT32_MAX;
    range.maxPixelError = 0U;
    constexpr uint32_t kRangeSupportsVRR = 0x10U;
    range.supportedSyncFlags = kIORangeSupportsSeparateSyncs | (vrr ? kRangeSupportsVRR : 0U);
    range.supportedSignalLevels = 0;
    range.supportedSignalConfigs = 0;
    range.minFrameRate = 10U;
    range.maxFrameRate = 1000U;
    range.minLineRate = 10000U;
    range.maxHorizontalTotal = limits.maxRasterTotal;
    range.maxVerticalTotal = limits.maxRasterTotal;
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
    range.minHorizontalBlankingClocks = 1U;
    range.maxHorizontalBlankingClocks = limits.maxSyncBlankEnd;
    range.minHorizontalSyncOffsetClocks = 1U;
    range.maxHorizontalSyncOffsetClocks = limits.maxSyncBlankEnd;
    range.minHorizontalPulseWidthClocks = 1U;
    range.maxHorizontalPulseWidthClocks = limits.maxSyncBlankEnd;
    range.minVerticalActiveClocks = 200U;
    range.maxVerticalActiveClocks = maxH;
    range.minVerticalBlankingClocks = 1U;
    range.maxVerticalBlankingClocks = limits.maxSyncBlankEnd;
    range.minVerticalSyncOffsetClocks = 1U;
    range.maxVerticalSyncOffsetClocks = limits.maxSyncBlankEnd;
    range.minVerticalPulseWidthClocks = 1U;
    range.maxVerticalPulseWidthClocks = limits.maxSyncBlankEnd;
    range.maxNumLinks = 0U;
    range.minLink0PixelClock = static_cast<UInt32>(range.minPixelClock / 1000ULL);
    range.maxLink0PixelClock = static_cast<UInt32>(range.maxPixelClock / 1000ULL);
    range.minLink1PixelClock = range.minLink0PixelClock;
    range.maxLink1PixelClock = range.maxLink0PixelClock;
    const auto rgb = NVRMOutputCaps::lane(caps.depths, 0);
    const auto y444 = NVRMOutputCaps::lane(caps.depths, NVRMOutputCaps::k444);
    const auto y422 = NVRMOutputCaps::lane(caps.depths, NVRMOutputCaps::k422);
    range.supportedPixelEncoding = (rgb ? kIORangePixelEncodingRGB444 : 0U) |
                                   (y444 ? kIORangePixelEncodingYCbCr444 : 0U) |
                                   (y422 ? kIORangePixelEncodingYCbCr422 : 0U) |
                                   (caps.yuv420 ? kIORangePixelEncodingYCbCr420 : 0U);
    if (!range.supportedPixelEncoding)
        range.supportedPixelEncoding = kIORangePixelEncodingRGB444;
    constexpr uint32_t depths = kIORangeBitsPerColorComponent6 |
                                kIORangeBitsPerColorComponent8 |
                                kIORangeBitsPerColorComponent10 |
                                kIORangeBitsPerColorComponent12;
    range.supportedBitsPerColorComponent = (rgb | y444 | y422) & depths;
    if (!range.supportedBitsPerColorComponent)
        range.supportedBitsPerColorComponent = kIORangeBitsPerColorComponent8;
    range.supportedColorimetryModes = kIORangeColorimetryNativeRGB |
                                      kIORangeColorimetrysRGB |
                                      kIORangeColorimetryDCIP3 |
                                      kIORangeColorimetryBT601 |
                                      kIORangeColorimetryBT709;
    range.supportedDynamicRangeModes = kIORangeDynamicRangeSDR;
    if (caps.hdrDepths) {
        // CoreDisplay emits 10-bit HDR10 candidates below 4K50 even when hardware outputs 12-bit.
        range.supportedBitsPerColorComponent |= kIORangeBitsPerColorComponent10;
        range.supportedColorimetryModes |= kIORangeColorimetryBT2020 | kIORangeColorimetryBT2100;
        range.supportedDynamicRangeModes |= kIORangeDynamicRangeHDR10;
    }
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
