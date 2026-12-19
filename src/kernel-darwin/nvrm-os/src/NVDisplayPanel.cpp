//
// NVDisplayPanel.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <IOKit/IOLib.h>
#include <IOKit/graphics/IODisplay.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

static constexpr uint32_t kLinearMax = 65535U;
static constexpr uint32_t kUsableMin = kLinearMax / 100U;
static constexpr uint64_t kPanelMaxSquared = static_cast<uint64_t>(kPanelMax) * kPanelMax;

// Only the optical scale uses gamma. NVKMS takes the calibrated perceptual percentage directly.
static uint32_t panelToLinear(uint32_t level) {
    if (!level) {
        return 0;
    }
    if (level >= kPanelMax) {
        return kLinearMax;
    }
    const uint64_t scaled = static_cast<uint64_t>(level) * level * kLinearMax;
    const uint32_t linear = static_cast<uint32_t>((scaled + kPanelMaxSquared / 2U) / kPanelMaxSquared);
    return linear ? linear : 1U;
}

static uint32_t linearToPanel(uint32_t linear) {
    if (!linear) {
        return 0;
    }
    if (linear >= kLinearMax) {
        return kPanelMax;
    }
    const uint64_t squared = (linear * kPanelMaxSquared + kLinearMax / 2U) / kLinearMax;
    uint32_t low = 1;
    uint32_t high = kPanelMax;
    // For integer n, sqrt(n) rounds above m exactly when n exceeds m * (m + 1).
    while (low < high) {
        const uint32_t mid = (low + high) / 2U;
        if (squared > mid * (mid + 1U)) {
            low = mid + 1U;
        } else {
            high = mid;
        }
    }
    return low;
}

static bool setPanelParameters(OSDictionary *params, uint32_t level, uint32_t linear, bool probe) {
    if (probe) {
        return IODisplay::setParameter(params, gIODisplayBrightnessProbeKey, level) &&
               IODisplay::setParameter(params, gIODisplayLinearBrightnessProbeKey, linear);
    }
    return IODisplay::setParameter(params, gIODisplayBrightnessKey, level) &&
           IODisplay::setParameter(params, gIODisplayLinearBrightnessKey, linear) &&
           IODisplay::setParameter(
               params, gIODisplayUsableLinearBrightnessKey, linear < kUsableMin ? kUsableMin : linear);
}

class NVPanelParameters : public IODisplayParameterHandler {
    OSDeclareDefaultStructors(NVPanelParameters);
    NVDisplayPanelController *_owner = nullptr;

public:
    void bind(NVDisplayPanelController &owner) { _owner = &owner; }
    bool setDisplay(IODisplay *display) override;
    bool doIntegerSet(OSDictionary *, const OSSymbol *key, UInt32 value) override;
    bool doDataSet(const OSSymbol *, OSData *) override { return false; }
    bool doUpdate() override { return true; }
};

OSDefineMetaClassAndStructors(NVPanelParameters, IODisplayParameterHandler);

static OSDictionary *makeParameters(IODisplay *display, uint32_t level, uint32_t power) {
    OSObject *old = display->copyProperty(gIODisplayParametersKey);
    auto *existing = OSDynamicCast(OSDictionary, old);
    auto *merged = existing ? OSDictionary::withDictionary(existing) : OSDictionary::withCapacity(8);
    OSSafeReleaseNULL(old);
    auto *params = OSDictionary::withCapacity(7);
    if (!merged || !params) {
        OSSafeReleaseNULL(merged);
        OSSafeReleaseNULL(params);
        return nullptr;
    }
    const uint32_t linear = panelToLinear(level);
    const bool ok =
        IODisplay::addParameter(params, gIODisplayBrightnessKey, 0, kPanelMax) &&
        IODisplay::addParameter(params, gIODisplayLinearBrightnessKey, 0, kLinearMax) &&
        IODisplay::addParameter(params, gIODisplayUsableLinearBrightnessKey, kUsableMin, kLinearMax) &&
        IODisplay::addParameter(params, gIODisplayBrightnessProbeKey, 0, kPanelMax) &&
        IODisplay::addParameter(params, gIODisplayLinearBrightnessProbeKey, 0, kLinearMax) &&
        setPanelParameters(params, level, linear, false) &&
        setPanelParameters(params, level, linear, true) &&
        IODisplay::addParameter(params, gIODisplayPowerStateKey, kIODisplayPowerStateOff, kIODisplayPowerStateOn) &&
        IODisplay::setParameter(params, gIODisplayPowerStateKey, power) &&
        IODisplay::addParameter(params, gIODisplayParametersCommitKey, 0, 0) &&
        merged->merge(params) &&
        display->setProperty(gIODisplayParametersKey, merged);
    merged->release();

    if (!ok) {
        params->release();
        return nullptr;
    }
    return params;
}

bool NVPanelParameters::setDisplay(IODisplay *display) {
    auto *connection = display ? display->getConnection() : nullptr;
    if (!connection || connection->getConnection() != 0) {
        return false;
    }
    // Retaining the provider pins its embedded controller through a concurrent detach.
    auto *parent = copyParentEntry(gIOServicePlane);
    uint32_t level = 0;
    uint32_t power = 0;
    bool ok = false;
    if (parent && parent == connection->getFramebuffer() && _owner->readParameters(this, level, power)) {
        if (auto *params = makeParameters(display, level, power)) {
            ok = _owner->installParameters(this, params);
            params->release();
        }
    }
    OSSafeReleaseNULL(parent);
    return ok;
}

bool NVPanelParameters::doIntegerSet(OSDictionary *params, const OSSymbol *key, UInt32 value) {
    auto *parent = copyParentEntry(gIOServicePlane);
    const bool ok = parent && _owner->setParameter(this, params, key, value);
    OSSafeReleaseNULL(parent);
    return ok;
}

void NVDisplayPanelController::init(NVRMOpenAdapter *adapter, uint32_t index, IOLock *gate) {
    _adapter = adapter;
    _headIndex = index;
    _gate = gate;
}

void NVDisplayPanelController::destroy() {
    OSSafeReleaseNULL(_parameters);
    OSSafeReleaseNULL(_panelHandler);
}

void NVDisplayPanelController::disable() {
    _hasBacklight = false;
    _output = 0;
    OSSafeReleaseNULL(_parameters);
}

bool NVDisplayPanelController::probe(bool internal,
                                     NvKmsKapiDisplay display,
                                     NvKmsConnectorSignalFormat signal,
                                     uint32_t &percent,
                                     bool preserveOnFailure) {
    if (!internal) {
        if (_internalPanel) {
            NVRMOpenRegistry::nvkmsResetBacklight(_adapter, _headIndex);
        }
        return false;
    }
    NVNvkmsDeviceRef dev(_adapter);
    return dev.get() && NVRMOpenRegistry::nvkmsProbeBacklight(_adapter,
                                                              display,
                                                              _headIndex,
                                                              signal == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP,
                                                              &percent,
                                                              preserveOnFailure);
}

bool NVDisplayPanelController::applyPanel(
    bool internal, bool hasBacklight, uint32_t percent, bool newSink, IOService *&retired) {
    const bool samePanel = _internalPanel && internal && !newSink;
    const bool changed = _internalPanel != internal || _hasBacklight != hasBacklight || (_internalPanel && newSink);
    retired = nullptr;
    if (!samePanel || !hasBacklight) {
        retired = _panelHandler;
        _panelHandler = nullptr;
        disable();
    }
    if (!samePanel) {
        _brightnessValid = false;
        _restorePending = false;
    }
    if (hasBacklight && !_brightnessValid) {
        _brightnessValid = true;
        _brightness = (percent * kPanelMax + 50U) / 100U;
        _panelPower = kIODisplayPowerStateOn;
    }
    _internalPanel = internal;
    _hasBacklight = hasBacklight;
    return changed;
}

bool NVDisplayPanelController::readParameters(IOService *caller, uint32_t &level, uint32_t &power) {
    NVScopedLock guard(_gate);
    if (!_hasBacklight || _panelHandler != caller) {
        return false;
    }
    level = _brightness;
    power = _panelPower;
    return true;
}

bool NVDisplayPanelController::installParameters(IOService *caller, OSDictionary *parameters) {
    NVScopedLock guard(_gate);
    if (!_hasBacklight || _panelHandler != caller) {
        return false;
    }
    parameters->retain();
    OSSafeReleaseNULL(_parameters);
    _parameters = parameters;
    return true;
}

bool NVDisplayPanelController::setParameter(IOService *caller,
                                            OSDictionary *params,
                                            const OSSymbol *key,
                                            UInt32 value) {
    if (!key || !params) {
        return false;
    }
    NVScopedLock guard(_gate);
    if (!_hasBacklight || _panelHandler != caller || !_parameters) {
        return false;
    }
    // A platform calibration handler can replace a parameter with a different range.
    auto *entry = _parameters->getObject(key);
    if (!entry || (entry != params && entry != params->getObject(key))) {
        return false;
    }
    if (key == gIODisplayParametersCommitKey) {
        return true;
    }
    if (key == gIODisplayPowerStateKey) {
        return setLevel(_brightness, value) == kIOReturnSuccess && IODisplay::setParameter(_parameters, key, value);
    }
    if (key == gIODisplayUsableLinearBrightnessKey) {
        SInt32 current = 0;
        return IODisplay::getIntegerRange(_parameters, key, &current, nullptr, nullptr) &&
               value == static_cast<uint32_t>(current);
    }
    const bool probe = key == gIODisplayBrightnessProbeKey || key == gIODisplayLinearBrightnessProbeKey;
    const bool isLinear = key == gIODisplayLinearBrightnessKey || key == gIODisplayLinearBrightnessProbeKey;
    const uint32_t max = isLinear ? kLinearMax : kPanelMax;
    const uint32_t clamped = value > max ? max : value;
    // Either scale can lose precision on a round trip. Preserve both values during modeset replay.
    SInt32 current = 0;
    const bool replay = !probe &&
                        IODisplay::getIntegerRange(_parameters, key, &current, nullptr, nullptr) &&
                        clamped == static_cast<uint32_t>(current);
    if (replay) {
        return setLevel(_brightness, _panelPower) == kIOReturnSuccess;
    }
    const uint32_t level = isLinear ? linearToPanel(clamped) : clamped;
    const uint32_t linear = isLinear ? clamped : panelToLinear(clamped);
    return (probe || setLevel(level, _panelPower) == kIOReturnSuccess) &&
           setPanelParameters(_parameters, level, linear, probe);
}

void NVDisplayPanelController::publishHandler(IOService *provider, IOService *retired) {
    if (retired) {
        retired->terminate(kIOServiceRequired);
        retired->release();
    }
    NVScopedLock guard(_gate);
    if (_hasBacklight == (_panelHandler != nullptr)) {
        return;
    }
    IOService *old = _panelHandler;
    _panelHandler = nullptr;
    guard.unlock();
    if (old) {
        old->terminate(kIOServiceRequired);
        old->release();
        return;
    }
    auto *handler = OSTypeAlloc(NVPanelParameters);
    if (!handler) {
        return;
    }
    handler->bind(*this);
    if (!handler->init() || !handler->attach(provider)) {
        handler->release();
        return;
    }
    if (!handler->start(provider)) {
        handler->detach(provider);
        handler->release();
        return;
    }
    // IOGraphics checks for a backlight service once on first open. Never displace an existing platform provider.
    if (auto *match = IOService::nameMatching("backlight")) {
        IOService *service = IOService::copyMatchingService(match);
        match->release();
        if (!service) {
            handler->setName("backlight");
        }
        OSSafeReleaseNULL(service);
    }
    guard.lock();
    if (!_hasBacklight || _panelHandler) {
        guard.unlock();
        handler->stop(provider);
        handler->detach(provider);
        handler->release();
        return;
    }
    _panelHandler = handler;
    handler->retain();
    guard.unlock();
    handler->registerService(kIOServiceSynchronous);
    handler->release();
}

static uint32_t panelPercent(uint32_t level, uint32_t power) {
    if (!level || power == kIODisplayPowerStateOff) {
        return 0;
    }
    const uint32_t percent = (level * 100U + kPanelMax / 2U) / kPanelMax;
    return power == kIODisplayPowerStateMinUsable || !percent ? 1U : percent;
}

IOReturn NVDisplayPanelController::setLevel(uint32_t brightness, uint32_t power) {
    if (!_hasBacklight) {
        return kIOReturnUnsupported;
    }
    if (power > kIODisplayPowerStateOn) {
        return kIOReturnBadArgument;
    }
    const uint32_t level = brightness > kPanelMax ? kPanelMax : brightness;
    const uint32_t percent = panelPercent(level, power);
    if (_restorePending || percent != panelPercent(_brightness, _panelPower)) {
        if (!_output || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            _restorePending = true;
        } else {
            NVNvkmsDeviceRef dev(_adapter);
            if (!dev.get() || !NVRMOpenRegistry::nvkmsSetBacklight(_adapter, _output, percent, _restorePending)) {
                return kIOReturnIOError;
            }
            _restorePending = false;
        }
    }
    _brightness = level;
    _panelPower = power;
    return kIOReturnSuccess;
}

void NVDisplayPanelController::setOutput(NvKmsKapiDisplay display, bool restore) {
    _output = _hasBacklight ? display : 0;
    if (!_output) {
        if (_hasBacklight && restore) {
            _restorePending = true;
        }
        return;
    }
    if (!restore && !_restorePending) {
        return;
    }
    NVNvkmsDeviceRef dev(_adapter);
    _restorePending = !dev.get() || !NVRMOpenRegistry::nvkmsSetBacklight(
                                        _adapter, _output, panelPercent(_brightness, _panelPower), true);
    if (_restorePending) {
        NVRM_LOG("head[%u]: panel brightness restore failed", _headIndex);
    }
}
