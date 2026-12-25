//
// NVVideoEncodeSession.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoContext.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVVideoSession.hpp"
#include "NVGeForce/NVVideoEncoder.hpp"

class NVVideoEncodeSession final : public NVVideoSession {
    friend class NVVideoContext;
    NVEncodePicture picture;
    NVEncodeHistory history {};
    NVEncodeLayout layout;
    NVVideoBuffer upload;
    uint32_t number, idrID, encodeStamp, baseOffset;

    IOReturn launch(NVVideoPlanes &source);
    IOReturn finish(NVVideoResource &output, uint32_t bytes);
};

void NVVideoContext::releaseEncoder() {
    if (_encoder)
        _encoder->close();
    _encoder = nullptr;
}

IOReturn NVVideoEncodeSession::launch(NVVideoPlanes &source) {
    auto &l = layout;
    vendevtBarrierRec barrier {};
    const auto cls = accel->getGpuInfo().classes.clsNvenc;
    const auto *entryClass = nvVideoEncodeClass(cls);
    if (!entryClass)
        return kIOReturnUnsupported;
    const bool tu = entryClass->tu10x();
    if (!frame) {
        if (tu) {
            if (!l.initTu10x(picture))
                return kIOReturnUnsupported;
        } else
            l.init(picture);
        if (!upload.allocate(accel, vas, uint64_t(l.recon) + 65536, false))
            return kIOReturnNoMemory;
        baseOffset = static_cast<uint32_t>((65536 - (upload.address() & 65535)) & 65535);
        memset(upload.bytes(), 0, upload.length());
        const IOReturn rc = clearVram(uint64_t(l.bytes) - l.recon + 65536, barrier);
        if (rc != kIOReturnSuccess)
            return rc;
    }
    auto *base = static_cast<uint8_t *>(upload.bytes()) + baseOffset;
    const auto *pixels = source.waitForSystemCopy(engine, accel->getEventMachine());
    if (!pixels || generation != resetGeneration())
        return kIOReturnAborted;
    NVVideoMapping input(pixels, 0, source.length(), false);
    const auto *src = input.bytes();
    if (!src)
        return kIOReturnBadArgument;
    for (unsigned i = 0; i < 2; ++i) {
        const auto &b = source.blits[i];
        nvEncodeTile(base + l.input + (i ? l.luma : 0),
                     l.pitch * (picture.depth == 10 ? 2U : 1U),
                     src + b.linearOffsetBytes,
                     b.linearRowPitch,
                     b.lineBytes,
                     b.heightEl,
                     l.codedHeight >> i,
                     i ? (picture.depth == 10 ? 2 : 1) : 0,
                     l.codedWidth * (picture.depth == 10 ? 2U : 1U));
    }
    if (!frame && picture.rate && !tu)
        NVEncodeSetup::initializeRate(*reinterpret_cast<nvenc_persistent_state_s *>(base + l.state), picture);
    memset(base + l.status, 0, l.statusSize);
    memset(base + l.output, 0, l.streamSize);
    if (frame && picture.idr)
        idrID ^= 1;
    number = picture.idr ? 0 : number + 1;
    const uint64_t va = upload.address() + baseOffset;
    const uint64_t vram = (dpb.address() + 65535) & ~65535ULL;
    auto *setup = reinterpret_cast<NVEncodeSetup *>(base);
    const uint32_t words = setup->pack(picture, l, cls, va, static_cast<uint32_t>(frame), number, idrID, vram, history);
    if (!words)
        return kIOReturnUnsupported;
    NVGpfifoWireEntry entry {va + offsetof(NVEncodeSetup, commands), words, 1};
    const auto rc = submit(entry, barrier, &encodeStamp);
    if (rc == kIOReturnSuccess) {
        history.advance(picture);
        ++frame;
    }
    return rc;
}

IOReturn NVVideoEncodeSession::finish(NVVideoResource &output, uint32_t bytes) {
    if (frame != retired + 1 || bytes != sizeof(NVEncodeResult) + picture.capacity)
        return kIOReturnBadArgument;
    if (static_cast<int32_t>(engine->getCompletedStamp() - encodeStamp) < 0)
        return kIOReturnNotReady;
    const auto *base = static_cast<const uint8_t *>(upload.bytes()) + baseOffset;
    const auto &l = layout;
    const auto cls = accel->getGpuInfo().classes.clsNvenc;
    const auto *policy = nvVideoEncodeClass(cls);
    if (!policy || generation != resetGeneration() || !engine->stampCompletedByHardware(encodeStamp))
        return kIOReturnAborted;
    const auto *setup = reinterpret_cast<const NVEncodeSetup *>(base);
    const uint32_t completed = __atomic_load_n(&setup->completed, __ATOMIC_ACQUIRE);
    const auto index = static_cast<uint32_t>(retired);
    if (completed != policy->payload(index)) {
        NVGFX_LOG("NVENC class 0x%x incomplete frame %u, completed %u", cls, index, completed);
        return kIOReturnIOError;
    }
    NVEncodeResult result {};
    NVEncodeReport status;
    if (!status.parse(base + l.status, picture, l.layout, policy->index(index, number), l.streamSize, result) ||
        (policy->tu10x() && memcmp(base + l.output + status.offset(), "\0\0\0\1", 4))) {
        NVGFX_LOG("NVENC class 0x%x failed frame %u, error %u, ucode %u, completed %u",
                  cls,
                  index,
                  status.error(),
                  status.ucodeError(),
                  completed);
        return kIOReturnIOError;
    }
    NVVideoMapping mapping(output, 0, bytes, true);
    auto *dst = mapping.bytes();
    if (!dst)
        return kIOReturnBadArgument;
    memcpy(dst + sizeof(result), base + l.output + status.offset(), result.bytes);
    memcpy(dst, &result, sizeof(result));
    ++retired;
    return kIOReturnSuccess;
}

IOReturn NVVideoContext::encode(const NVVideoRequest &request, bool retire) {
    auto *task = OSDynamicCast(NVTask, getGPUTask());
    auto *events = _accel->getEventMachine();
    auto *slots = eventSlots(request.fenceIndex);
    const auto &gpu = _accel->getGpuInfo();
    if (!task ||
        !task->getRmVASpace() ||
        !events ||
        !slots ||
        !gpu.nvencEngineCount ||
        _decoder ||
        (_encoder && (_encoder->failed || request.codec != _encoder->codec)) ||
        !nvEncodeEnvelope(request,
                          nvVideoImplementedEncodeMask(gpu.arch, gpu.classes.clsNvenc),
                          _encoder ? (retire ? _encoder->retired : _encoder->frame) : 0,
                          retire))
        return kIOReturnBadArgument;
    if (_encoder && _encoder->generation != _encoder->resetGeneration()) {
        _encoder->shutdown();
        return kIOReturnAborted;
    }
    NVVideoResource buffer;
    if (!buffer.prepareBuffer(*this, task, request.inputResource))
        return kIOReturnBadArgument;
    if (retire) {
        if (!_encoder)
            return kIOReturnBadArgument;
        const auto rc = _encoder->finish(buffer, request.inputBytes);
        if (rc == kIOReturnSuccess)
            events->initEvent(&slots[request.fenceIndex]);
        else if (rc == kIOReturnIOError || rc == kIOReturnAborted)
            _encoder->shutdown();
        return rc;
    }
    if (_encoder && _encoder->frame != _encoder->retired)
        return kIOReturnBusy;
    NVEncodePicture picture {};
    if (!buffer.snapshot(request, &picture, sizeof(picture), nullptr))
        return kIOReturnBadArgument;
    if (!nvEncodeValidate(picture,
                          request.codec,
                          _encoder ? _encoder->frame : 0,
                          _encoder ? &_encoder->picture : nullptr,
                          gpu.classes.clsNvenc))
        return kIOReturnBadArgument;
    NVVideoPlanes planes;
    if (!planes.prepare(*this, task, request, buffer) ||
        planes.surface->getWidth() != picture.width ||
        planes.surface->getHeight() != picture.height ||
        planes.surface->getAllocSize() > (256U << 20) ||
        !planes.matchesDepth(picture.depth))
        return kIOReturnBadArgument;
    NVVideoPlaneGeometry g {};
    g.surfaceWidth = g.copyWidth = picture.width;
    g.surfaceHeight = g.copyHeight = picture.height;
    g.bps = picture.depth == 10 ? 2 : 1;
    if (!planes.describe(g) || planes.blits[1].linearOffsetBytes > (256U << 20))
        return kIOReturnBadArgument;
    if (!_encoder) {
        _encoder = new NVVideoEncodeSession();
        if (!_encoder)
            return kIOReturnNoMemory;
        if (!_encoder->init(_accel, NVRM_ENGINE_NVENC, request.codec)) {
            _encoder->shutdown();
            return kIOReturnNoResources;
        }
    }
    _encoder->picture = picture;
    const auto rc = _encoder->launch(planes);
    if (rc == kIOReturnSuccess)
        publish(_encoder->engine, &slots[request.fenceIndex]);
    else
        _encoder->shutdown();
    return rc;
}
