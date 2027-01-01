//
// NVVideoContext.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoContext.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVVideoResources.hpp"
#include "ioaccel_abi/ioaccel_video.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVVideoCapabilities.hpp"

OSDefineMetaClassAndStructors(NVVideoContext, super);

NVVideoContext *NVVideoContext::withAccelerator(NVAccelerator *accel) {
    if (!accel)
        return nullptr;
    const auto &gpu = accel->getGpuInfo();
    const bool canDecode = gpu.nvdecEngineCount &&
                           gpu.classes.clsCopy &&
                           nvVideoDecodeSupported(gpu.arch, gpu.classes.clsNvdec, kNVVideoCodecH264);
    const bool canEncode =
        gpu.nvencEngineCount && gpu.classes.clsCopy && nvVideoImplementedEncodeMask(gpu.arch, gpu.classes.clsNvenc);
    if (!canDecode && !canEncode)
        return nullptr;
    auto *context = OSTypeAlloc(NVVideoContext);
    if (context)
        context->_accel = accel;
    return context;
}

IOAccelEvent *NVVideoContext::eventSlots(uint32_t index) {
    if (index >= IOAccelVideoABI::eventBytes(this) / sizeof(IOAccelEvent))
        return nullptr;
    return IOAccelVideoABI::eventSlots(this);
}

void NVVideoContext::publish(NVChannel *channel, IOAccelEvent *slot) {
    auto &event = IOAccelVideoABI::contextEvent(this);
    channel->setEventStamp(&event);
    _accel->getEventMachine()->copyEvent(&event, slot);
}

static bool videoToken(uint16_t token) {
    return token == kNVVideoDecode ||
           token == kNVVideoDecodeRetire ||
           token == kNVVideoEncode ||
           token == kNVVideoEncodeRetire;
}

void NVVideoContext::free() {
    releaseDecoder();
    releaseEncoder();
    super::free();
}

void NVVideoContext::contextStop() {
    releaseDecoder();
    releaseEncoder();
    super::contextStop();
}

void NVVideoContext::processSidebandToken(IOAccelCommandStreamInfo &info) {
    const auto token = IOAccelVideoABI::token(&info);
    if (!videoToken(token)) {
        super::processSidebandToken(info);
        return;
    }
    // Cover the entire frame, including the gap between the engine push and its trailing stamp.
    NVAccelerator::AccelLock accelLock(_accel);
    NVAccelerator::GpuUse use(_accel);
    if (!use) {
        setContextError(static_cast<uint32_t>(kIOReturnNotReady));
        return;
    }
    NVVideoRequest request {};
    if (IOAccelVideoABI::dwords(&info) != kNVVideoRequestDwords || IOAccelVideoABI::flags(&info) != 0) {
        setContextError(static_cast<uint32_t>(kIOReturnBadArgument));
        return;
    }
    memcpy(&request, IOAccelVideoABI::payload(&info), sizeof(request));
    IOReturn rc;
    if (token == kNVVideoDecode)
        rc = decode(request);
    else if (token == kNVVideoDecodeRetire)
        rc = retireDecode(request);
    else
        rc = encode(request, token == kNVVideoEncodeRetire);
    if (token == kNVVideoDecodeRetire && rc == kIOReturnNotReady)
        return;
    if (rc != kIOReturnSuccess)
        setContextError(static_cast<uint32_t>(rc));
}

void NVVideoContext::discardSidebandToken(IOAccelCommandStreamInfo &info) {
    const auto token = IOAccelVideoABI::token(&info);
    if (!videoToken(token))
        super::discardSidebandToken(info);
}
