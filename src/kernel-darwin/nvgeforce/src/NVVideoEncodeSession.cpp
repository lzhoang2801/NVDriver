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
    NVVideoBuffer upload, tiled, linear;
    IOAccelResource2 *readers[2] {};
    alignas(8) IOAccelEvent producers {};
    uint32_t number, idrID, encodeStamp, baseOffset, copyStamp;

    void retireJobs() override;
    void abortEncode() {
        if (shutdown())
            retireJobs();
    }
    uint64_t tiledAddress() const { return (tiled.address() + 65535) & ~65535ULL; }
    IOReturn tileOnCpu(NVVideoPlanes &source);
    IOReturn transfer(const NVVideoBuffer &src,
                      uint64_t offset,
                      const NVPagingTexBlitDesc *blits,
                      uint32_t count,
                      const vendevtBarrierRec *wait);
    IOReturn padInput(const NVVideoPlanes &source);
    IOReturn copyInput(NVVideoPlanes &source, vendevtBarrierRec &barrier);

    IOReturn launch(NVVideoPlanes &source);
    IOReturn finish(NVVideoResource &output, uint32_t bytes);
};

void NVVideoContext::releaseEncoder() {
    if (_encoder)
        _encoder->close();
    _encoder = nullptr;
}

void NVVideoEncodeSession::retireJobs() {
    linear.reset();
    for (auto *&plane : readers) {
        if (plane) {
            plane->complete();
            OSSafeReleaseNULL(plane);
        }
    }
}

IOReturn NVVideoEncodeSession::tileOnCpu(NVVideoPlanes &source) {
    auto *base = static_cast<uint8_t *>(upload.bytes()) + baseOffset;
    const auto &l = layout;
    if (!source.waitForRead(engine, accel->getEventMachine()) || stateLost())
        return kIOReturnAborted;
    auto *shadow = source.storage->videoReadback();
    if (!shadow || stateLost())
        return kIOReturnAborted;
    NVVideoMapping input(shadow, 0, source.length(), false);
    const auto *src = input.bytes();
    if (!src)
        return kIOReturnBadArgument;
    const uint32_t bps = picture.depth == 10 ? 2 : 1;
    for (unsigned i = 0; i < 2; ++i) {
        const auto &b = source.blits[i];
        nvEncodeTile(base + l.input + (i ? l.luma : 0),
                     l.pitch * bps,
                     src + b.linearOffsetBytes,
                     b.linearRowPitch,
                     b.lineBytes,
                     b.heightEl,
                     b.blackwellGobKind,
                     l.codedHeight >> i,
                     i ? bps : 0,
                     l.codedWidth * bps);
    }
    return kIOReturnSuccess;
}

IOReturn NVVideoEncodeSession::transfer(const NVVideoBuffer &src,
                                        uint64_t offset,
                                        const NVPagingTexBlitDesc *blits,
                                        uint32_t count,
                                        const vendevtBarrierRec *wait) {
    copy->incrementStamp();
    vendevtCommandRec stamp {};
    copy->writeStampCommand(nullptr, &stamp);
    const auto rc = copy->emitPagingCopyTexture(
        src.address() + offset, tiledAddress(), blits, count, !src.inVram(), false, wait, &stamp);
    if (rc != kIOReturnSuccess)
        copy->abortUnsentStamp(stamp.value);
    else
        copyStamp = stamp.value;
    return rc;
}

IOReturn NVVideoEncodeSession::padInput(const NVVideoPlanes &source) {
    // Dimensions are fixed for the session. Seed only the right and bottom strips from the unused CPU input slot.
    NVPagingTexBlitDesc edges[4];
    unsigned count = 0;
    const uint32_t width = layout.codedWidth * (picture.depth == 10 ? 2U : 1U);
    auto *base = static_cast<uint8_t *>(upload.bytes()) + baseOffset + layout.input;
    for (unsigned i = 0; i < 2; ++i) {
        const auto &b = source.blits[i];
        uint32_t bytes = 0;
        for (unsigned bottom = 0; bottom < 2; ++bottom) {
            const uint32_t columns = bottom ? width : width - b.lineBytes;
            const uint32_t rows = bottom ? b.tiledFullHeightEl - b.heightEl : b.heightEl;
            if (!columns || !rows)
                continue;
            auto &d = edges[count++];
            d = b;
            d.linearOffsetBytes = b.tiledOffsetBytes;
            d.linearRowPitch = d.lineBytes = columns;
            d.heightEl = rows;
            d.tiledOriginXBytes = bottom ? 0 : b.lineBytes;
            d.tiledOriginYEl = bottom ? b.heightEl : 0;
            if (columns * rows > bytes)
                bytes = columns * rows;
        }
        auto *fill = base + b.tiledOffsetBytes;
        if (i && picture.depth == 10) {
            for (uint32_t j = 0; j < bytes / 2; ++j)
                reinterpret_cast<uint16_t *>(fill)[j] = 0x8000;
        } else
            memset(fill, i ? 0x80 : 0, bytes);
    }
    return count ? transfer(upload, baseOffset + layout.input, edges, count, nullptr) : kIOReturnSuccess;
}

IOReturn NVVideoEncodeSession::copyInput(NVVideoPlanes &source, vendevtBarrierRec &barrier) {
    const bool needsKind = source.blits[0].blackwellGobKind || source.blits[1].blackwellGobKind;
    const bool canCopy = !needsKind || accel->getGpuInfo().classes.clsCopy >= kClsCopyBlackwellB;
    const bool first = !tiled.address();
    const bool pinned = canCopy && linear.pin(accel, vas, source, NVRM_MEM_FLAG_READ_ONLY);
    if (pinned && first && !tiled.allocate(accel, vas, layout.output - layout.input + 65536, true))
        linear.reset();

    const uint64_t dpbBytes = uint64_t(layout.bytes) - layout.recon + 65536;
    if (!frame && linear.address()) {
        const auto rc = clearVram(dpbBytes, barrier);
        if (rc != kIOReturnSuccess) {
            // Only a failed DPB allocation precedes all COPY work. Give up optional input VRAM and retry on CPU.
            if (rc != kIOReturnNoMemory || dpb.address())
                return rc;
            linear.reset();
            tiled.reset();
        }
    }
    if (!linear.address()) {
        const auto rc = tileOnCpu(source);
        if (rc != kIOReturnSuccess || frame)
            return rc;
        return clearVram(dpbBytes, barrier);
    }
    for (unsigned i = 0; i < 2; ++i) {
        auto &b = source.blits[i];
        b.tiledOffsetBytes = i ? layout.luma : 0;
        b.tiledRowPitch = b.tiledFullWidthBytes = layout.pitch * (picture.depth == 10 ? 2U : 1U);
        b.tiledFullHeightEl = layout.codedHeight >> i;
        b.linearToTiled = 1;
    }
    if (first) {
        const auto rc = padInput(source);
        if (rc != kIOReturnSuccess)
            return rc;
    }
    if (stateLost())
        return kIOReturnAborted;
    accel->getEventMachine()->initEvent(&producers);
    for (unsigned i = 0; i < 2; ++i)
        readers[i] = source.resources[i].bind(copy, &producers, false);
    vendevtBarrierRec wait {};
    copy->writeEventBarrierCommand(nullptr, &producers, &wait);
    const auto rc = transfer(linear, 0, source.blits, 2, &wait);
    // Publish the COPY reader stamp now. Keep both prepares and the private import until hardware completion.
    for (auto *plane : readers)
        plane->removeFromChannel(copy);
    if (rc != kIOReturnSuccess)
        return rc;
    // DPB clear and optional padding precede both plane copies on the same FIFO.
    barrier.count = 1;
    barrier.entries[0] = vendevtBarrierEntry {copy->getStampIndex(), copyStamp};
    return kIOReturnSuccess;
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
            l.init(picture, *entryClass);
        if (!upload.allocate(accel, vas, uint64_t(l.recon) + 65536, false))
            return kIOReturnNoMemory;
        baseOffset = static_cast<uint32_t>((65536 - (upload.address() & 65535)) & 65535);
        if (!tu)
            memset(static_cast<uint8_t *>(upload.bytes()) + baseOffset + l.state, 0, l.recon - l.state);
    }
    auto *base = static_cast<uint8_t *>(upload.bytes()) + baseOffset;
    const uint32_t bps = picture.depth == 10 ? 2 : 1;
    for (unsigned i = 0; i < 2; ++i)
        source.blits[i].blackwellGobKind = entryClass->blackwellCf() ? nvVideoGobKind(bps << i) : 0;
    const auto inputRc = copyInput(source, barrier);
    if (inputRc != kIOReturnSuccess)
        return inputRc;
    if (stateLost())
        return kIOReturnAborted;
    if (!frame && picture.rate && !tu)
        NVEncodeSetup::initializeRate(*reinterpret_cast<nvenc_persistent_state_s *>(base + l.state), picture);
    // Both codecs report a 128-byte picture status. Slice statistics and payload are output-only.
    memset(base + l.status, 0, sizeof(nvenc_pic_stat_s));
    // Invalidate the Annex B marker checked at retirement even if the previous frame used the same offset.
    if (tu)
        memset(base + l.output + NVEncodeReport::tuStart(picture), 0, 4);
    if (frame && picture.idr)
        idrID ^= 1;
    number = picture.idr ? 0 : number + 1;
    const uint64_t va = upload.address() + baseOffset;
    const uint64_t vram = (dpb.address() + 65535) & ~65535ULL;
    auto *setup = reinterpret_cast<NVEncodeSetup *>(base);
    const uint64_t input = linear.address() ? tiledAddress() : 0;
    const uint32_t words =
        setup->pack(picture, l, cls, va, static_cast<uint32_t>(frame), number, idrID, vram, history, input);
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
    if (linear.address()) {
        if (static_cast<int32_t>(copy->getCompletedStamp() - copyStamp) < 0)
            return kIOReturnNotReady;
        if (!copy->stampCompletedByHardware(copyStamp) ||
            !accel->getEventMachine()->isEventHardwareComplete(&producers))
            return kIOReturnAborted;
        retireJobs();
    }
    if (static_cast<int32_t>(engine->getCompletedStamp() - encodeStamp) < 0)
        return kIOReturnNotReady;
    const auto *base = static_cast<const uint8_t *>(upload.bytes()) + baseOffset;
    const auto &l = layout;
    const auto cls = accel->getGpuInfo().classes.clsNvenc;
    const auto *policy = nvVideoEncodeClass(cls);
    if (!policy || stateLost() || !engine->stampCompletedByHardware(encodeStamp))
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
    if (_encoder && _encoder->stateLost()) {
        _encoder->abortEncode();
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
            _encoder->abortEncode();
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
            _encoder->abortEncode();
            return kIOReturnNoResources;
        }
    }
    _encoder->picture = picture;
    const auto rc = _encoder->launch(planes);
    if (rc == kIOReturnSuccess)
        publish(_encoder->engine, &slots[request.fenceIndex]);
    else
        _encoder->abortEncode();
    return rc;
}
