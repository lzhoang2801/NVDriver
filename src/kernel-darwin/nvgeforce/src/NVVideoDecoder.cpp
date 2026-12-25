//
// NVVideoDecoder.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoContext.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVVideoSession.hpp"
#include "NVGeForce/NVVideoCapabilities.hpp"
#include "NVGeForce/NVVideoDecodeState.hpp"

struct NVVideoFlight {
    NVVideoBuffer upload;
    NVVideoOutput *output;
    IOAccelResource2 *planes[2];
    uint32_t stamp;
    uint8_t slot;

    void retire() {
        for (auto *&plane : planes) {
            if (plane) {
                plane->complete();
                OSSafeReleaseNULL(plane);
            }
        }
        if (output)
            output->retire();
        output = nullptr;
    }
};

class NVVideoDecoder final : public NVVideoSession {
    friend class NVVideoContext;
    NVVideoFlight queue[kNVVideoDepth];
    NVVideoOutput outputs[kNVVideoOutputCount];
    NVVideoDecodeState *state = nullptr;

    void retireJobs() override;
    ~NVVideoDecoder() override;
    NVVideoOutput *outputFor(IOAccelMemory *mem, uint64_t bytes);
    bool load(const NVVideoRequest &request, size_t header, const NVVideoResource &input, NVVideoBuffer &upload);
    IOReturn launch(NVVideoBuffer &upload);
    IOReturn transfer(NVVideoPlanes &planes, NVVideoFlight &job);
    IOReturn retire(uint32_t index, IOAccelEvent *slots);
};

void NVVideoDecoder::retireJobs() {
    for (auto &job : queue)
        job.retire();
}

NVVideoDecoder::~NVVideoDecoder() { delete state; }

void NVVideoContext::releaseDecoder() {
    if (_decoder)
        _decoder->close();
    _decoder = nullptr;
}

NVVideoOutput *NVVideoDecoder::outputFor(IOAccelMemory *mem, uint64_t bytes) {
    if (!bytes || bytes > mem->getLength() || mem->getLength() > (128U << 20))
        return nullptr;
    NVVideoOutput *victim = nullptr;
    for (auto &entry : outputs)
        entry.dropReplaced();
    for (auto &entry : outputs) {
        if (entry.owns(mem)) {
            if (entry.inFlight())
                return nullptr;
            if (entry.matches(bytes))
                return &entry;
            victim = &entry;
            break;
        }
        if (!entry.inFlight() && (!victim || entry.lastUse() < victim->lastUse()))
            victim = &entry;
    }
    if (!victim)
        return nullptr;
    if (!victim->pin(accel, vas, mem, bytes))
        return nullptr;
    return victim;
}

bool NVVideoDecoder::load(const NVVideoRequest &request,
                          size_t header,
                          const NVVideoResource &input,
                          NVVideoBuffer &upload) {
    const bool isVp9 = codec == kNVVideoCodecVP9;
    // VP9 retirement still owns the previous frame plan and probability counts.
    if (isVp9 && frame != retired)
        return false;
    const uint32_t bytes = request.inputBytes - static_cast<uint32_t>(header);
    const uint32_t padded = ((bytes + 255U) & ~255U) + (isVp9 ? 64 : 16);
    const uint32_t allocation = (state->uploadSize() + padded + 4095U) & ~4095U;
    if (allocation > upload.length()) {
        if (!upload.allocate(accel, vas, allocation, false))
            return false;
    }
    return state->load(request, input, upload, padded, !dpb.address(), accel->getGpuInfo().classes.clsNvdec);
}

IOReturn NVVideoDecoder::launch(NVVideoBuffer &upload) {
    vendevtBarrierRec barrier {};
    if (!dpb.address() && codec == kNVVideoCodecVP9) {
        if (!dpb.allocate(accel, vas, state->dpbBytes(), false))
            return kIOReturnNoMemory;
        memset(dpb.bytes(), 0, dpb.length());
    } else if (!dpb.address()) {
        const IOReturn rc = clearVram(state->dpbBytes(), barrier);
        if (rc != kIOReturnSuccess)
            return rc;
    }
    // A recycled picture slot may still be the source of a copy on the other channel.
    for (uint64_t i = retired; i < frame; ++i) {
        const auto &prev = queue[i % kNVVideoDepth];
        if (prev.slot == state->slot()) {
            barrier.count = 1;
            barrier.entries[0] = vendevtBarrierEntry {copy->getStampIndex(), prev.stamp};
        }
    }
    const auto entry = state->pack(upload, dpb, accel->getGpuInfo().classes.clsNvdec, static_cast<uint32_t>(frame));
    return entry.dwordCount ? submit(entry, barrier) : kIOReturnNoSpace;
}

IOReturn NVVideoDecoder::transfer(NVVideoPlanes &planes, NVVideoFlight &job) {
    IOAccelEvent deps {};
    accel->getEventMachine()->initEvent(&deps);
    for (unsigned i = 0; i < 2; i++)
        job.planes[i] = planes.resources[i].bind(copy, &deps);
    engine->setEventStamp(&deps);
    vendevtBarrierRec barrier {};
    copy->writeEventBarrierCommand(nullptr, &deps, &barrier);
    copy->incrementStamp();
    vendevtCommandRec stamp {};
    copy->writeStampCommand(nullptr, &stamp);
    IOReturn rc = copy->emitPagingCopyTexture(
        job.output->address(), dpb.address(), planes.blits, 2, !dpb.inVram(), !job.output->inVram(), &barrier, &stamp);
    if (rc != kIOReturnSuccess) {
        copy->abortUnsentStamp(stamp.value);
        for (auto *plane : job.planes)
            plane->removeFromChannel(copy);
        return rc;
    }
    // Leaving the channel records the stamp of the copy on the storage. Only then may the planes become current: a reader
    // that finds them valid must also find the event to wait for.
    for (auto *plane : job.planes)
        plane->removeFromChannel(copy);
    for (auto *plane : job.planes)
        plane->dirtyLevel(0U, 0U);
    job.stamp = stamp.value;
    job.slot = state->slot();
    job.output->submit(frame + 1);
    // Later submissions use speculative DPB state. Check every predecessor before publishing a result.
    state->commit();
    ++frame;
    return kIOReturnSuccess;
}

IOReturn NVVideoDecoder::retire(uint32_t index, IOAccelEvent *slots) {
    if (failed || index >= kNVVideoDepth)
        return kIOReturnBadArgument;
    const uint64_t end = retired + (index + kNVVideoDepth - retired % kNVVideoDepth) % kNVVideoDepth;
    if (end >= frame)
        return kIOReturnBadArgument;
    if (generation != resetGeneration()) {
        shutdown();
        return kIOReturnAborted;
    }
    const uint32_t completed = copy->getCompletedStamp();
    if (static_cast<int32_t>(completed - queue[index].stamp) < 0)
        return kIOReturnNotReady;
    for (; retired <= end; ++retired) {
        const unsigned current = retired % kNVVideoDepth;
        auto &job = queue[current];
        if (generation != resetGeneration() ||
            !copy->stampCompletedByHardware(job.stamp) ||
            !state->validReport(job.upload)) {
            shutdown();
            return kIOReturnIOError;
        }
        state->finish(dpb, accel->getGpuInfo().classes.clsCopy >= kClsCopyBlackwellB);
        job.retire();
        accel->getEventMachine()->initEvent(&slots[current]);
    }
    return kIOReturnSuccess;
}

IOReturn NVVideoContext::retireDecode(uint32_t index) {
    auto *slots = eventSlots(index);
    return _decoder && slots ? _decoder->retire(index, slots) : kIOReturnBadArgument;
}

IOReturn NVVideoContext::decode(const NVVideoRequest &request) {
    auto *task = OSDynamicCast(NVTask, getGPUTask());
    auto *slots = eventSlots(request.fenceIndex);
    if (!task || !task->getRmVASpace() || !_accel->getEventMachine() || _encoder || (_decoder && _decoder->failed))
        return kIOReturnNotReady;
    const auto &gpu = _accel->getGpuInfo();
    if (!slots ||
        request.fenceIndex >= kNVVideoDepth ||
        !gpu.nvdecEngineCount ||
        !gpu.classes.clsCopy ||
        !nvVideoDecodeSupported(gpu.arch, gpu.classes.clsNvdec, request.codec) ||
        (_decoder && _decoder->codec != request.codec) ||
        request.reserved ||
        (request.inputOffset & 4095U))
        return kIOReturnBadArgument;
    const auto header = NVVideoDecodeState::headerSize(request.codec);
    if (!header || request.inputBytes <= header || request.inputBytes > header + kNVVideoMaxStream)
        return kIOReturnBadArgument;
    NVVideoResource input;
    NVVideoPlanes planes;
    if (!input.prepareBuffer(*this, task, request.inputResource) ||
        !planes.prepare(*this, task, request, input) ||
        (request.codec == kNVVideoCodecH264 && !planes.matchesDepth(8)))
        return kIOReturnBadArgument;
    if (!_decoder) {
        _decoder = new NVVideoDecoder();
        if (!_decoder)
            return kIOReturnNoMemory;
        _decoder->state = NVVideoDecodeState::create(request.codec);
        if (!_decoder->state || !_decoder->init(_accel, NVRM_ENGINE_NVDEC, request.codec)) {
            _decoder->shutdown();
            return kIOReturnNoResources;
        }
    }
    auto &s = *_decoder;
    if (s.generation != s.resetGeneration()) {
        s.shutdown();
        return kIOReturnAborted;
    }
    if (request.fenceIndex != s.frame % kNVVideoDepth || s.frame - s.retired >= kNVVideoDepth)
        return kIOReturnBadArgument;
    auto &job = s.queue[request.fenceIndex];
    if (!s.load(request, header, input, job.upload) || !s.state->describe(planes))
        return kIOReturnBadArgument;
    job.output = s.outputFor(planes.resources[0].memory(), planes.length());
    IOReturn rc = job.output ? s.launch(job.upload) : kIOReturnNoResources;
    if (rc == kIOReturnSuccess)
        rc = s.transfer(planes, job);
    if (rc == kIOReturnSuccess)
        publish(s.copy, &slots[request.fenceIndex]);
    else
        s.shutdown();
    return rc;
}
