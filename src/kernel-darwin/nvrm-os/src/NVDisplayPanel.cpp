//
// NVDisplayPanel.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <kern/thread.h>
#include <IOKit/IOLib.h>
#include <IOKit/graphics/IODisplay.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

static constexpr uint32_t kLinearMax = 65535U;
static constexpr SInt32 kUsableMin = kLinearMax / 100U;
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
    const auto perceptual = static_cast<SInt32>(level);
    const auto optical = static_cast<SInt32>(linear);
    if (probe) {
        return IODisplay::setParameter(params, gIODisplayBrightnessProbeKey, perceptual) &&
               IODisplay::setParameter(params, gIODisplayLinearBrightnessProbeKey, optical);
    }
    return IODisplay::setParameter(params, gIODisplayBrightnessKey, perceptual) &&
           IODisplay::setParameter(params, gIODisplayLinearBrightnessKey, optical) &&
           IODisplay::setParameter(
               params, gIODisplayUsableLinearBrightnessKey, optical < kUsableMin ? kUsableMin : optical);
}

class NVPanelParameters : public IODisplayParameterHandler {
    OSDeclareDefaultStructors(NVPanelParameters);
    NVDisplayPanelController *_owner = nullptr;

public:
    void bind(NVDisplayPanelController &owner) { _owner = &owner; }
    bool retiringFor(const NVDisplayPanelController *owner) const { return _owner == owner || isInactive(); }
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
        IODisplay::setParameter(params, gIODisplayPowerStateKey, static_cast<SInt32>(power)) &&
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

void NVDisplayPanelController::waitForIo() {
    // Sleepers can reacquire the gate out of order after a slow firmware write.
    const auto ticket = _nextWriter++;
    while (_busy || ticket != _servingWriter) {
        IOLockSleep(_gate, &_busy, THREAD_UNINT);
    }
    if (++_servingWriter != _nextWriter) {
        IOLockWakeup(_gate, &_busy, false);
    }
}

void NVDisplayPanelController::finishIo() {
    _busy = false;
    if (_servingWriter != _nextWriter) {
        IOLockWakeup(_gate, &_busy, false);
    }
}

void NVDisplayPanelController::disable() {
    _hasBacklight = false;
    _output = 0;
    if (_busy) {
        waitForIo();
    }
    OSSafeReleaseNULL(_parameters);
}

bool NVDisplayPanelController::probe(bool internal,
                                     NvKmsKapiDisplay display,
                                     NvKmsConnectorSignalFormat signal,
                                     uint32_t &percent) {
    // Reserve the backend until applyPanel publishes the matching sink under the gate.
    NVScopedLock guard(_gate);
    if (!internal && !_internalPanel) {
        return false;
    }
    waitForIo();
    _busy = true;
    guard.unlock();
    if (!internal) {
        NVRMOpenRegistry::nvkmsResetBacklight(_adapter, _headIndex);
        return false;
    }
    NVNvkmsDeviceRef dev(_adapter);
    return dev.get() && NVRMOpenRegistry::nvkmsProbeBacklight(
                            _adapter, display, _headIndex, signal == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP, &percent);
}

bool NVDisplayPanelController::applyPanel(
    bool internal, bool hasBacklight, uint32_t percent, bool newSink, IOService *&retired) {
    if (_busy) {
        finishIo();
    }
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
    waitForIo();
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
        return setLevel(guard, _brightness, value) &&
               IODisplay::setParameter(_parameters, key, static_cast<SInt32>(value));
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
        return setLevel(guard, _brightness, _panelPower);
    }
    const uint32_t level = isLinear ? linearToPanel(clamped) : clamped;
    const uint32_t linear = isLinear ? clamped : panelToLinear(clamped);
    return (probe || setLevel(guard, level, _panelPower)) && setPanelParameters(_parameters, level, linear, probe);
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
    // A retiring handler can still match alongside a platform provider. Check every match before naming ours.
    if (auto *match = IOService::nameMatching("backlight")) {
        auto *services = IOService::getMatchingServices(match);
        match->release();
        bool available = true;
        if (services) {
            while (auto *service = services->getNextObject()) {
                auto *panel = OSDynamicCast(NVPanelParameters, service);
                if (!panel || !panel->retiringFor(this)) {
                    available = false;
                    break;
                }
            }
            services->release();
        }
        if (available) {
            handler->setName("backlight");
        }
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

bool NVDisplayPanelController::setLevel(NVScopedLock &guard, uint32_t brightness, uint32_t power) {
    if (power > kIODisplayPowerStateOn) {
        return false;
    }
    const uint32_t percent = panelPercent(brightness, power);
    while (_restorePending || percent != panelPercent(_brightness, _panelPower)) {
        if (!_output || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            _restorePending = true;
            break;
        }
        const auto output = _output;
        const auto epoch = _outputEpoch;
        const bool restore = _restorePending;
        _busy = true;
        guard.unlock();
        NVNvkmsDeviceRef dev(_adapter);
        const bool ok = dev.get() && NVRMOpenRegistry::nvkmsSetBacklight(_adapter, output, percent, restore);
        dev.release();
        guard.lock();
        finishIo();
        if (!_hasBacklight) {
            return false;
        }
        if (epoch != _outputEpoch) {
            continue;
        }
        _restorePending = !ok;
        if (!ok) {
            return false;
        }
        break;
    }
    _brightness = brightness;
    _panelPower = power;
    return true;
}

bool NVDisplayPanelController::setOutput(NvKmsKapiDisplay display, bool restore) {
    if (!_hasBacklight) {
        return false;
    }
    if (restore || display != _output) {
        ++_outputEpoch;
        _output = display;
        _restorePending |= restore || _busy;
    }
    return _output && _restorePending && !_busy;
}

void NVDisplayPanelController::restore() {
    NVScopedLock guard(_gate);
    if (_output && _restorePending && !_busy && !setLevel(guard, _brightness, _panelPower) && _hasBacklight) {
        NVRM_LOG("head[%u]: panel brightness restore failed", _headIndex);
    }
}
