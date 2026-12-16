//
// NVVideoContext.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoContext.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVCommandQueue.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVVideoDecode.hpp"
#include "NVGeForce/NVVideoHEVCDecode.hpp"
#include "NVGeForce/NVVideoVP9Decode.hpp"
#include "NVGeForce/NVVideoCodecs.hpp"
#include "NVGeForce/NVVideoEncoder.hpp"

OSDefineMetaClassAndStructors(NVVideoContext, super);

template <typename T> static inline T &accelField(void *object, size_t offset) {
    return *reinterpret_cast<T *>(static_cast<uint8_t *>(object) + offset);
}

struct NVVideoPlaneGeometry {
    uint32_t surfaceWidth, surfaceHeight;
    uint32_t copyWidth, copyHeight;
    uint32_t bps;
    uint32_t tiledPitch;
    uint64_t tiledOffset[2];
    uint32_t tiledHeight[2];
};

class NVVideoResource {
    IOAccelResource2 *_resource = nullptr;
    IOAccelMemoryMap *_map = nullptr;

public:
    NVVideoResource() = default;
    NVVideoResource(const NVVideoResource &) = delete;
    NVVideoResource &operator=(const NVVideoResource &) = delete;

    ~NVVideoResource() {
        if (_resource) {
            _resource->complete();
            _resource->release();
        }
    }

    bool prepare(IOAccelResource2 *res, NVTask *task) {
        res->retain();
        if (!res->prepare()) {
            res->release();
            return false;
        }
        _resource = res;
        _map = accelField<IOAccelMemoryMap *>(res, 0x40);
        return _map && accelField<IOAccelTask *>(_map, 0x90) == task && _map->getGPUVirtualAddress() && memory();
    }

    IOAccelMemory *memory() const { return accelField<IOAccelMemory *>(_map, 0x18); }

    IOMemoryMap *mapBytes(uint64_t bytes, bool write) const {
        auto *md = nvGetSysMemoryDescriptor(memory());
        if (!md || !bytes || bytes > _map->getLength() || bytes > md->getLength() || bytes > memory()->getLength())
            return nullptr;
        const IOOptionBits options = write ? kIOMapAnywhere : (kIOMapAnywhere | kIOMapReadOnly);
        auto *mapping = md->createMappingInTask(kernel_task, 0, options, 0, bytes);
        if (mapping && (!mapping->getVirtualAddress() || mapping->getLength() < bytes))
            OSSafeReleaseNULL(mapping);
        return mapping;
    }

    bool snapshot(const NVVideoDecode &request, void *header, size_t headerBytes, uint8_t *stream) const {
        const uint64_t off = request.inputOffset;
        const uint64_t size = request.inputBytes;
        IOMemoryDescriptor *md = nvGetSysMemoryDescriptor(memory());
        if (!md ||
            off > _map->getLength() ||
            size > _map->getLength() - off ||
            off > md->getLength() ||
            size > md->getLength() - off)
            return false;
        // Validate only the private snapshot. The client can still write its resource during submission.
        IOMemoryMap *mapping = md->createMappingInTask(kernel_task, 0, kIOMapAnywhere | kIOMapReadOnly, off, size);
        if (!mapping)
            return false;
        const auto *src = reinterpret_cast<const uint8_t *>(mapping->getVirtualAddress());
        const bool valid = src && mapping->getLength() >= size;
        if (valid) {
            memcpy(header, src, headerBytes);
            memcpy(stream, src + headerBytes, size - headerBytes);
        }
        mapping->release();
        return valid;
    }

    bool plane(const IOSurface *surface, unsigned index, const NVVideoPlaneGeometry &g, NVPagingTexBlitDesc &d) const {
        const size_t offset = surface->getPlaneOffset(index);
        const size_t size = surface->getPlaneSize(index);
        const size_t pitch = surface->getPlaneBytesPerRow(index);
        const size_t base = surface->getClientAlignedOffset();
        const uint64_t length = _map->getLength();
        const uint32_t elementBytes = g.bps << index;
        const uint32_t planeWidth = (g.copyWidth + index) >> index;
        const uint32_t planeHeight = (g.copyHeight + index) >> index;
        if (surface->getPlaneWidth(index) != ((g.surfaceWidth + index) >> index) ||
            surface->getPlaneHeight(index) != ((g.surfaceHeight + index) >> index) ||
            surface->getPlaneBytesPerElement(index) != elementBytes ||
            !pitch ||
            pitch < static_cast<uint64_t>(planeWidth) * elementBytes ||
            pitch > UINT32_MAX ||
            planeHeight > size / pitch ||
            offset > surface->getAllocSize() ||
            size > surface->getAllocSize() - offset ||
            base > UINT32_MAX ||
            offset > UINT32_MAX - base ||
            accelField<uint32_t>(_resource, 0xfc) != base + offset ||
            base + offset > length ||
            size > length - (base + offset))
            return false;
        d.linearOffsetBytes = base + offset;
        d.linearRowPitch = static_cast<uint32_t>(pitch);
        d.tiledOffsetBytes = g.tiledOffset[index];
        d.tiledRowPitch = g.tiledPitch;
        d.tiledFullWidthBytes = g.tiledPitch;
        d.tiledFullHeightEl = g.tiledHeight[index];
        d.tiledDepthEl = 1;
        d.lineBytes = planeWidth * elementBytes;
        d.heightEl = planeHeight;
        d.yLog2 = 1;
        d.blackwellGobKind = static_cast<uint8_t>(elementBytes == 1 ? 1 : elementBytes == 2 ? 2 : 0);
        return true;
    }

    IOAccelResource2 *bind(NVChannel *channel, IOAccelEvent *dependencies) {
        nvMergeResourceEventsIntoBarrier(channel, _resource, dependencies, true);
        _resource->addToChannel(channel, 1U);
        auto *bound = _resource;
        _resource = nullptr;
        return bound;
    }
};

// NVDEC offset methods carry a 32-bit address in 256-byte units.
static constexpr uint64_t kNVVideoVaSize = 1ULL << 40;

struct NVVideoBuffer {
    NVRMMemoryHandle *memory;
    uint64_t va;
    uint64_t size;
    void *cpu;

    void release(NVAccelerator *accel, NVRMVASpaceHandle *vas) {
        if (va)
            nvrm_kpi_unmap_gpu_va(accel->getRmAdapter(), vas, memory, va);
        if (memory)
            nvrm_kpi_free_memory(accel->getRmAdapter(), memory);
        *this = NVVideoBuffer {};
    }

    bool allocate(NVAccelerator *accel, NVRMVASpaceHandle *vas, uint64_t bytes, bool vram) {
        auto *rm = accel->getRmAdapter();
        const uint32_t flags =
            vram ? (NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_GPU_CACHED) : (NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED);
        NVRMMemoryDesc desc {};
        if ((vram && !accel->canAdmitVramAllocation(bytes)) ||
            nvrm_kpi_alloc_memory(rm, bytes, flags, &memory, &desc) != kIOReturnSuccess)
            return false;
        cpu = desc.kernelCpuAddr;
        size = desc.sizeBytes;
        if (size < bytes ||
            (!vram && (!cpu || (reinterpret_cast<uintptr_t>(cpu) & 4095U))) ||
            nvrm_kpi_map_gpu_va(rm, vas, memory, 0, 0, size, 0, &va) != kIOReturnSuccess ||
            !va ||
            (va & 255) ||
            va >= kNVVideoVaSize ||
            size > kNVVideoVaSize - va) {
            release(accel, vas);
            return false;
        }
        if (vram)
            accel->accountVramAlloc(size);
        return true;
    }
};

struct NVVideoOutput {
    NVVideoBuffer mapping;
    IOAccelMemory *backing;
    IOMemoryDescriptor *descriptor;
    uint64_t length;
    uint64_t used;
    bool busy;

    void release(NVAccelerator *accel, NVRMVASpaceHandle *vas) {
        mapping.release(accel, vas);
        if (backing) {
            backing->complete();
            backing->release();
        }
        *this = NVVideoOutput {};
    }

    bool pin(NVRMOpenAdapter *rm, NVRMVASpaceHandle *vas, IOAccelMemory *mem, uint64_t bytes) {
        // Keep the backing wired until after the private VA has been unmapped.
        if (!mem->prepare())
            return false;
        mem->retain();
        backing = mem;
        descriptor = nvGetSysMemoryDescriptor(mem);
        length = bytes;
        uint64_t *pages = nullptr;
        uint32_t count = 0;
        if (!descriptor ||
            !nvExtractPagesFromAccelMemory(mem, bytes, &pages, &count) ||
            nvrm_kpi_import_phys_memory_owned(rm, pages, count, nvSysMemoryImportFlags(mem), &mapping.memory) !=
                kIOReturnSuccess)
            return false;
        mapping.size = static_cast<uint64_t>(count) << 12;
        return nvrm_kpi_map_gpu_va(rm, vas, mapping.memory, 0, 0, mapping.size, 0, &mapping.va) == kIOReturnSuccess &&
               mapping.va;
    }
};

struct NVVideoFlight {
    NVVideoBuffer upload;
    NVVideoOutput *output;
    IOAccelResource2 *planes[2];
    uint32_t stamp;
    uint8_t slot;
    uint8_t hevc;
    uint8_t vp9;

    void retire(NVChannel *channel) {
        for (auto *&plane : planes) {
            if (plane) {
                plane->removeFromChannel(channel);
                plane->complete();
                OSSafeReleaseNULL(plane);
            }
        }
        if (output)
            output->busy = false;
        output = nullptr;
    }

    bool valid(uint32_t macroblocks) const {
        if (hevc) {
            const auto *picture = static_cast<const volatile NVVideoHevcUpload *>(upload.cpu);
            return picture->completed == 1 && !picture->status.error_status && !picture->status.slice_header_error_code;
        }
        if (vp9) {
            const auto *picture = static_cast<const volatile NVVideoVp9Upload *>(upload.cpu);
            return picture->completed == 1 && !picture->status.error_status && !picture->status.slice_header_error_code;
        }
        const auto *buffer = static_cast<const volatile NVVideoUpload *>(upload.cpu);
        const auto &report = buffer->status;
        return buffer->completed == 1 &&
               !report.error_status &&
               !report.slice_header_error_code &&
               !report.mbs_in_error &&
               report.mbs_correctly_decoded == macroblocks;
    }
};

struct NVVideoSession {
    NVAccelerator *accel;
    NVRMVASpaceHandle *vas;
    NVChannel *decode;
    NVChannel *copy;
    uint64_t stamps;
    uint32_t generation;
    uint64_t frame, retired;
    uint32_t valid;
    uint16_t widthMB, heightMB;
    uint8_t maxRefs;
    bool failed;
    NVVideoFlight queue[kNVVideoDepth];
    NVVideoOutput outputs[kNVVideoOutputCount];
    NVVideoBuffer dpb;
    NVH264Picture picture;
    NVH264Layout layout;
    NVH264Reference refs[17];
    uint8_t h264Recovery;
    uint32_t codec;
    NVHEVCPicture hevc;
    NVHEVCLayout hevcLayout;
    int32_t slotPoc[kNVHEVCMaxSlots];
    uint16_t hevcWidth, hevcHeight;
    uint8_t hevcDepth, hevcSlots;
    NVVP9Picture vp9Pic;
    NVVP9Tracker vp9, vp9Next;
    NVVP9Frame vp9Frame, vp9Done;
    NVVP9Plan vp9Plan, vp9DonePlan;
    NVVP9Layout vp9Layout;
    uint32_t vp9Stream;
    uint16_t vp9Width, vp9Height;
    uint8_t vp9Depth, vp9Post, dpbVram;

    bool encoding;
    NVEncodePicture enc;
    NVEncodeHistory history;
    NVEncodeLayout layoutEnc;
    uint32_t number, idrID, encodeStamp, baseOffset;

    IOReturn clearEncodeVram(vendevtBarrierRec &barrier) {
        copy = NVChannel::withAccelerator(accel, NVRM_ENGINE_COPY, 1024, vas, stamps);
        if (!copy)
            return kIOReturnNoResources;
        const uint64_t bytes = layoutEnc.bytes - layoutEnc.recon;
        if (!dpb.allocate(accel, vas, bytes + 65536, true))
            return kIOReturnNoMemory;
        dpbVram = 1;
        copy->incrementStamp();
        vendevtCommandRec stamp {};
        copy->writeStampCommand(nullptr, &stamp);
        const IOReturn rc = copy->emitPagingZero(dpb.va, dpb.size, nullptr, &stamp);
        if (rc != kIOReturnSuccess) {
            copy->abortUnsentStamp(stamp.value);
            return rc;
        }
        barrier.count = 1;
        barrier.entries[0] = vendevtBarrierEntry {stamp.stampIndex, stamp.value};
        return kIOReturnSuccess;
    }

    IOReturn submitEncode(NVVideoResource &source, const NVPagingTexBlitDesc *planes) {
        auto &l = layoutEnc;
        auto &upload = queue[0].upload;
        vendevtBarrierRec barrier {};
        const auto cls = accel->getGpuInfo().classes.clsNvenc;
        const auto *entryClass = nvVideoEncodeClass(cls);
        if (!entryClass)
            return kIOReturnUnsupported;
        const bool tu = entryClass->layout == NVEncodeLayoutID::Tu10x;
        if (!frame) {
            if (tu) {
                if (!l.initTu10x(enc))
                    return kIOReturnUnsupported;
            } else
                l.init(enc);
            if (!upload.allocate(accel, vas, uint64_t(tu ? l.recon : l.bytes) + 65536, false))
                return kIOReturnNoMemory;
            baseOffset = static_cast<uint32_t>((65536 - (upload.va & 65535)) & 65535);
            memset(upload.cpu, 0, upload.size);
            if (tu) {
                const IOReturn rc = clearEncodeVram(barrier);
                if (rc != kIOReturnSuccess)
                    return rc;
            }
        }
        auto *base = static_cast<uint8_t *>(upload.cpu) + baseOffset;
        const uint64_t length = planes[1].linearOffsetBytes + uint64_t(planes[1].linearRowPitch) * planes[1].heightEl;
        auto *map = source.mapBytes(length, false);
        if (!map)
            return kIOReturnBadArgument;
        const auto *src = reinterpret_cast<const uint8_t *>(map->getVirtualAddress());
        for (unsigned i = 0; i < 2; ++i) {
            const auto &b = planes[i];
            nvEncodeTile(base + l.input + (i ? l.luma : 0),
                         l.pitch * (enc.depth == 10 ? 2U : 1U),
                         src + b.linearOffsetBytes,
                         b.linearRowPitch,
                         b.lineBytes,
                         b.heightEl,
                         tu ? (l.codedHeight >> i) : 0,
                         i ? (enc.depth == 10 ? 2 : 1) : 0,
                         tu ? l.codedWidth * (enc.depth == 10 ? 2U : 1U) : 0);
        }
        map->release();
        if (!frame && enc.rate && !tu)
            NVEncodeSetup::initializeRate(*reinterpret_cast<nvenc_persistent_state_s *>(base + l.state), enc);
        memset(base + l.status, 0, l.statusSize);
        memset(base + l.output, 0, l.streamSize);
        if (tu && frame && enc.idr)
            idrID ^= 1;
        number = enc.idr ? 0 : number + 1;
        if (!tu)
            number &= 255;
        const uint64_t va = upload.va + baseOffset;
        const uint64_t vram = (dpb.va + 65535) & ~65535ULL;
        auto *setup = reinterpret_cast<NVEncodeSetup *>(base);
        const uint32_t words = setup->pack(enc, l, cls, va, static_cast<uint32_t>(frame), number, idrID, vram, history);
        if (!words)
            return kIOReturnUnsupported;
        NVGpfifoWireEntry entry {va + offsetof(NVEncodeSetup, commands), words, 1};
        IOReturn rc =
            decode->submitGpfifoWithPrologue(&entry, 1, true, &barrier, true, false, false, -1, 0);
        if (rc != kIOReturnSuccess)
            return rc;
        decode->incrementStamp();
        vendevtCommandRec stamp {};
        decode->writeStampCommand(nullptr, &stamp);
        rc = decode->emitBarrierAndStamp(nullptr, &stamp, true);
        if (rc != kIOReturnSuccess) {
            decode->abortUnsentStamp(stamp.value);
            return rc;
        }
        history.advance(enc);
        encodeStamp = stamp.value;
        ++frame;
        return kIOReturnSuccess;
    }

    IOReturn finishEncode(NVVideoResource &output, uint32_t bytes) {
        if (frame != retired + 1 || bytes != sizeof(NVEncodeResult) + enc.capacity)
            return kIOReturnBadArgument;
        if (static_cast<int32_t>(decode->getCompletedStamp() - encodeStamp) < 0)
            return kIOReturnNotReady;
        const auto *base = static_cast<const uint8_t *>(queue[0].upload.cpu) + baseOffset;
        const auto &l = layoutEnc;
        nvenc_pic_stat_s status {};
        memcpy(&status, base + l.status, sizeof(status));
        NVEncodeResult result {};
        const bool tu = l.layout == NVEncodeLayoutID::Tu10x;
        if (reinterpret_cast<const volatile NVEncodeSetup *>(base)->completed != (tu ? uint32_t(frame) : 1U) ||
            generation != resetGeneration())
            return kIOReturnIOError;
        if (tu) {
            if (!nvTu10xReport(&status, enc, number, l.streamSize, result) ||
                memcmp(base + l.output + status.bitstream_start_pos, "\0\0\0\1", 4))
                return kIOReturnIOError;
        } else if (!nvEncodeReport(status, static_cast<uint32_t>(retired), l.streamSize, enc.capacity, result))
            return kIOReturnIOError;
        auto *map = output.mapBytes(bytes, true);
        if (!map)
            return kIOReturnBadArgument;
        auto *dst = reinterpret_cast<uint8_t *>(map->getVirtualAddress());
        memcpy(dst + sizeof(result), base + l.output + status.bitstream_start_pos, result.bytes);
        memcpy(dst, &result, sizeof(result));
        map->release();
        ++retired;
        return kIOReturnSuccess;
    }

    uint32_t resetGeneration() const {
        auto *base = static_cast<uint8_t *>(accel->getStampCpuPtr());
        return __atomic_load_n(reinterpret_cast<volatile uint32_t *>(base + NVAccelerator::kNVGlobalResetGenOff),
                               __ATOMIC_ACQUIRE);
    }

    void stop() {
        failed = true;
        if (decode)
            decode->shutdown();
        if (copy)
            copy->shutdown();
        for (auto &job : queue)
            job.retire(copy);
        for (auto &output : outputs)
            output.release(accel, vas);
    }

    void destroy() {
        stop();
        OSSafeReleaseNULL(copy);
        OSSafeReleaseNULL(decode);
        if (dpb.memory && dpbVram)
            accel->accountVramFree(dpb.size);
        dpb.release(accel, vas);
        for (auto &job : queue)
            job.upload.release(accel, vas);
        if (stamps)
            nvrm_kpi_unmap_gpu_va(accel->getRmAdapter(), vas, accel->getStampRmMemory(), stamps);
        if (vas)
            nvrm_kpi_vaspace_free(accel->getRmAdapter(), vas);
    }

    bool init(NVAccelerator *owner) {
        accel = owner;
        auto *rm = accel->getRmAdapter();
        if (!accel->getStampRmMemory() ||
            !accel->getStampCpuPtr() ||
            accel->getStampMemSize() < NVAccelerator::kNVGlobalResetGenOff + 4 ||
            nvrm_kpi_vaspace_alloc(rm, 0, kNVVideoVaSize, &vas) != kIOReturnSuccess ||
            nvrm_kpi_map_gpu_va(rm, vas, accel->getStampRmMemory(), 0, 0, accel->getStampMemSize(), 0, &stamps) !=
                kIOReturnSuccess ||
            !stamps)
            return false;
        generation = resetGeneration();
        decode = NVChannel::withAccelerator(accel, encoding ? NVRM_ENGINE_NVENC : NVRM_ENGINE_NVDEC, 1024, vas, stamps);
        if (!decode)
            return false;
        if (encoding)
            return true;
        copy = NVChannel::withAccelerator(accel, NVRM_ENGINE_COPY, 1024, vas, stamps);
        return copy != nullptr;
    }

    NVVideoOutput *outputFor(IOAccelMemory *mem, uint64_t bytes) {
        if (!bytes || bytes > mem->getLength() || mem->getLength() > (128U << 20))
            return nullptr;
        NVVideoOutput *victim = nullptr;
        for (auto &entry : outputs) {
            if (entry.backing == mem) {
                if (entry.busy)
                    return nullptr;
                if (entry.descriptor == nvGetSysMemoryDescriptor(mem) && entry.length == bytes)
                    return &entry;
                victim = &entry;
                break;
            }
            if (!entry.busy && (!victim || entry.used < victim->used))
                victim = &entry;
        }
        if (!victim)
            return nullptr;
        victim->release(accel, vas);
        if (!victim->pin(accel->getRmAdapter(), vas, mem, bytes))
            return nullptr;
        return victim;
    }

    bool load(const NVVideoDecode &request, const NVVideoResource &input, NVVideoBuffer &upload) {
        const bool isHevc = request.codec == kNVVideoCodecHEVC;
        const bool isVp9 = request.codec == kNVVideoCodecVP9;
        const size_t header = isVp9 ? sizeof(vp9Pic) : isHevc ? sizeof(hevc) : sizeof(picture);
        const uint32_t bytes = request.inputBytes - static_cast<uint32_t>(header);
        const uint32_t padded = NVH264Layout::align(bytes, 256) + (isVp9 ? 64 : 16);
        const uint32_t prefix = isVp9 ? sizeof(NVVideoVp9Upload) : isHevc ? sizeof(NVVideoHevcUpload) : sizeof(NVVideoUpload);
        const uint32_t allocation = NVH264Layout::align(prefix + padded, 4096);
        if (allocation > upload.size) {
            upload.release(accel, vas);
            if (!upload.allocate(accel, vas, allocation, false))
                return false;
        }
        auto *stream = static_cast<uint8_t *>(upload.cpu) + prefix;
        void *target = isVp9 ? static_cast<void *>(&vp9Pic) : isHevc ? static_cast<void *>(&hevc) : static_cast<void *>(&picture);
        if (!input.snapshot(request, target, header, stream))
            return false;
        memset(stream + bytes, 0, padded - bytes);
        if (isVp9)
            return loadVp9(stream, bytes, padded);
        return isHevc ? loadHevc(stream, bytes) : loadH264(stream, bytes);
    }

    bool loadH264(const uint8_t *stream, uint32_t bytes) {
        if (!nvValidateH264(picture, stream, bytes, h264Recovery))
            return false;
        if (!dpb.memory) {
            if (picture.refCount || !layout.derive(picture))
                return false;
            widthMB = picture.widthMB;
            heightMB = picture.heightMB;
            maxRefs = picture.maxRefs;
        } else if (picture.widthMB != widthMB || picture.heightMB != heightMB || picture.maxRefs != maxRefs)
            return false;
        for (unsigned i = 0; i < picture.refCount; i++) {
            const auto &r = picture.refs[i];
            const auto &prev = refs[r.slot];
            if (!(valid & (1U << r.slot)) ||
                prev.frameNum != r.frameNum ||
                prev.top != r.top ||
                prev.bottom != r.bottom)
                return false;
        }
        return true;
    }

    bool loadHevc(const uint8_t *stream, uint32_t bytes) {
        if (!nvValidateHEVC(hevc, stream, bytes))
            return false;
        if (!dpb.memory) {
            if (!nvHEVCIrap(hevc.nalType) ||
                !hevcLayout.derive(hevc, nvVideoNeedsIntraTop(accel->getGpuInfo().classes.clsNvdec)))
                return false;
            hevcWidth = hevc.width;
            hevcHeight = hevc.height;
            hevcDepth = hevc.bitDepth;
            hevcSlots = hevc.slotCount;
        } else if (hevc.width != hevcWidth ||
                   hevc.height != hevcHeight ||
                   hevc.bitDepth != hevcDepth ||
                   hevc.slotCount != hevcSlots)
            return false;
        for (unsigned i = 0; i < kNVHEVCMaxSlots; i++) {
            if (((hevc.refMask >> i) & 1U) && (!(valid & (1U << i)) || slotPoc[i] != hevc.refPoc[i]))
                return false;
        }
        return true;
    }

    bool loadVp9(uint8_t *stream, uint32_t bytes, uint32_t padded) {
        const uint32_t cls = accel->getGpuInfo().classes.clsNvdec;
        if (frame != retired || !nvValidateVP9Picture(vp9Pic, bytes))
            return false;
        if (!dpb.memory) {
            if (!vp9Layout.derive(vp9Pic.sessionWidth, vp9Pic.sessionHeight, vp9Pic.bitDepth, nvVideoNeedsIntraTop(cls)))
                return false;
            vp9Width = vp9Pic.sessionWidth;
            vp9Height = vp9Pic.sessionHeight;
            vp9Depth = vp9Pic.bitDepth;
            vp9.reset();
        } else if (vp9Pic.sessionWidth != vp9Width || vp9Pic.sessionHeight != vp9Height || vp9Pic.bitDepth != vp9Depth) {
            return false;
        }
        const NVVP9Admit session {vp9Width, vp9Height, vp9Depth, cls == 0xc4b0U ? 65U : 8U};
        uint32_t tile = 0;
        if (!nvVP9Admit(vp9Pic, stream, bytes, vp9, vp9Next, session, vp9Frame, vp9Plan, tile))
            return false;
        vp9Stream = bytes - tile;
        memmove(stream, stream + tile, vp9Stream);
        memset(stream + vp9Stream, 0, padded - vp9Stream);
        return true;
    }

    uint64_t sessionBytes() const { return codec == kNVVideoCodecHEVC ? hevcLayout.bytes : layout.bytes; }

    uint8_t currentSlot() const {
        return codec == kNVVideoCodecVP9 ? vp9Plan.slot : codec == kNVVideoCodecHEVC ? hevc.slot : picture.slot;
    }

    IOReturn clear(vendevtBarrierRec &barrier) {
        if (!dpb.allocate(accel, vas, sessionBytes(), true))
            return kIOReturnNoMemory;
        copy->incrementStamp();
        vendevtCommandRec stamp {};
        copy->writeStampCommand(nullptr, &stamp);
        const IOReturn rc = copy->emitPagingZero(dpb.va, dpb.size, nullptr, &stamp);
        if (rc != kIOReturnSuccess)
            copy->abortUnsentStamp(stamp.value);
        barrier.count = 1;
        barrier.entries[0] = vendevtBarrierEntry {stamp.stampIndex, stamp.value};
        return rc;
    }

    IOReturn submitDecode(NVVideoBuffer &upload) {
        vendevtBarrierRec barrier {};
        if (!dpb.memory && codec == kNVVideoCodecVP9) {
            if (!dpb.allocate(accel, vas, vp9Layout.bytes, false))
                return kIOReturnNoMemory;
            dpbVram = 0;
            memset(dpb.cpu, 0, dpb.size);
        } else if (!dpb.memory) {
            const IOReturn rc = clear(barrier);
            if (rc != kIOReturnSuccess)
                return rc;
            dpbVram = 1;
        }
        // A recycled picture slot may still be the source of a copy on the other channel.
        for (uint64_t i = retired; i < frame; ++i) {
            const auto &prev = queue[i % kNVVideoDepth];
            if (prev.slot == currentSlot()) {
                barrier.count = 1;
                barrier.entries[0] = vendevtBarrierEntry {copy->getStampIndex(), prev.stamp};
            }
        }
        uint32_t words;
        uint64_t commandVa;
        if (codec == kNVVideoCodecVP9) {
            auto *buffer = static_cast<NVVideoVp9Upload *>(upload.cpu);
            auto *area = static_cast<uint8_t *>(dpb.cpu);
            const auto &l = vp9Layout;
            nvVP9PackProbs(*reinterpret_cast<nvdec_vp9EntropyProbs_t *>(area + l.probsOffset), vp9Next.fc, vp9Frame);
            memset(area + l.countsOffset, 0, sizeof(nvdec_vp9EntropyCounts_t));
            memset(area + l.tilesOffset, 0, 4096);
            nvVP9TileSizes(vp9Frame, reinterpret_cast<uint16_t *>(area + l.tilesOffset));
            if (vp9Plan.clearSeg)
                memset(area + l.segOffset[vp9Plan.segRead], 0, l.segBytes);
            buffer->pack(vp9Frame, vp9Next, vp9Plan, l, vp9Stream);
            words = buffer->encode(vp9Plan,
                                   l,
                                   upload.va,
                                   upload.va + sizeof(NVVideoVp9Upload),
                                   dpb.va,
                                   nvVideoNeedsIntraTop(accel->getGpuInfo().classes.clsNvdec));
            commandVa = upload.va + offsetof(NVVideoVp9Upload, commands);
        } else if (codec == kNVVideoCodecHEVC) {
            auto *buffer = static_cast<NVVideoHevcUpload *>(upload.cpu);
            buffer->pack(hevc, hevcLayout);
            words = buffer->encode(hevc,
                                   hevcLayout,
                                   upload.va,
                                   dpb.va,
                                   nvVideoNeedsIntraTop(accel->getGpuInfo().classes.clsNvdec));
            commandVa = upload.va + offsetof(NVVideoHevcUpload, commands);
        } else {
            auto *buffer = static_cast<NVVideoUpload *>(upload.cpu);
            buffer->pack(picture, layout);
            words = buffer->encode(picture, layout, upload.va, dpb.va, static_cast<uint32_t>(frame));
            commandVa = upload.va + offsetof(NVVideoUpload, commands);
        }
        NVGpfifoWireEntry entry {commandVa, words, 1};
        IOReturn rc = decode->submitGpfifoWithPrologue(&entry, 1, true, &barrier, true, false, false, -1, 0);
        if (rc != kIOReturnSuccess)
            return rc;
        decode->incrementStamp();
        vendevtCommandRec stamp {};
        decode->writeStampCommand(nullptr, &stamp);
        rc = decode->emitBarrierAndStamp(nullptr, &stamp, true);
        if (rc != kIOReturnSuccess)
            decode->abortUnsentStamp(stamp.value);
        return rc;
    }

    IOReturn transfer(NVVideoResource *planes, NVVideoFlight &job, const NVPagingTexBlitDesc *blits) {
        IOAccelEvent deps {};
        accel->getEventMachine()->initEvent(&deps);
        for (unsigned i = 0; i < 2; i++)
            job.planes[i] = planes[i].bind(copy, &deps);
        decode->setEventStamp(&deps);
        vendevtBarrierRec barrier {};
        copy->writeEventBarrierCommand(nullptr, &deps, &barrier);
        copy->incrementStamp();
        vendevtCommandRec stamp {};
        copy->writeStampCommand(nullptr, &stamp);
        IOReturn rc =
            copy->emitPagingCopyTexture(job.output->mapping.va, dpb.va, blits, 2, false, true, &barrier, &stamp);
        if (rc != kIOReturnSuccess) {
            copy->abortUnsentStamp(stamp.value);
            return rc;
        }
        job.stamp = stamp.value;
        job.slot = currentSlot();
        job.hevc = codec == kNVVideoCodecHEVC;
        job.vp9 = codec == kNVVideoCodecVP9;
        job.output->used = frame + 1;
        job.output->busy = true;
        // Later submissions use speculative DPB state. Check every predecessor before publishing a result.
        if (codec == kNVVideoCodecVP9) {
            vp9 = vp9Next;
            vp9Done = vp9Frame;
            vp9DonePlan = vp9Plan;
            vp9Post = vp9Plan.extend || nvVP9NeedsCounts(vp9Frame);
        } else if (codec == kNVVideoCodecHEVC) {
            valid = hevc.refMask | (1U << hevc.slot);
            slotPoc[hevc.slot] = hevc.poc;
        } else {
            h264Recovery = nvH264NextRecovery(picture, h264Recovery);
            valid = 0;
            for (unsigned i = 0; i < picture.refCount; i++)
                valid |= 1U << picture.refs[i].slot;
            if (picture.reference) {
                valid |= 1U << picture.slot;
                refs[picture.slot] = NVH264Reference {picture.top, picture.bottom, picture.frameNum, picture.slot, 0};
            }
        }
        ++frame;
        return kIOReturnSuccess;
    }

    bool finishVp9() {
        if (!vp9Post)
            return true;
        vp9Post = 0;
        auto *area = static_cast<uint8_t *>(dpb.cpu);
        const auto &l = vp9Layout;
        const auto &f = vp9Done;
        if (vp9DonePlan.extend) {
            const bool blackwell = accel->getGpuInfo().arch == NVRM_ARCH_BLACKWELL;
            uint8_t *base = area + vp9DonePlan.slot * l.stride;
            const unsigned aw = (f.width + 63U) & ~63U, ah = (f.height + 63U) & ~63U;
            nvVP9ExtendPlane(base, nvVP9GobKind(blackwell, l.bps), l.pitch, f.width, f.height, aw, ah, l.bps);
            nvVP9ExtendPlane(base + l.lumaBytes,
                             nvVP9GobKind(blackwell, 2 * l.bps),
                             l.pitch,
                             (f.width + 1) / 2,
                             (f.height + 1) / 2,
                             aw / 2,
                             ah / 2,
                             2 * l.bps);
        }
        if (nvVP9NeedsCounts(f))
            nvVP9EndFrame(vp9, f, *reinterpret_cast<const nvdec_vp9EntropyCounts_t *>(area + l.countsOffset));
        return true;
    }

    IOReturn retire(uint32_t index, IOAccelEvent *slots) {
        const uint64_t end = retired + (index + kNVVideoDepth - retired % kNVVideoDepth) % kNVVideoDepth;
        if (failed || index >= kNVVideoDepth || end >= frame)
            return kIOReturnBadArgument;
        if (generation != resetGeneration()) {
            stop();
            return kIOReturnAborted;
        }
        const uint32_t completed = copy->getCompletedStamp();
        if (static_cast<int32_t>(completed - queue[index].stamp) < 0)
            return kIOReturnNotReady;
        for (; retired <= end; ++retired) {
            const unsigned current = retired % kNVVideoDepth;
            auto &job = queue[current];
            if (generation != resetGeneration() || !job.valid(widthMB * heightMB) || (job.vp9 && !finishVp9())) {
                stop();
                return kIOReturnIOError;
            }
            job.retire(copy);
            accel->getEventMachine()->initEvent(&slots[current]);
        }
        return kIOReturnSuccess;
    }
};

NVVideoContext *NVVideoContext::withAccelerator(NVAccelerator *accel) {
    if (!accel)
        return nullptr;
    const auto &gpu = accel->getGpuInfo();
    const bool canDecode = gpu.nvdecEngineCount &&
                           gpu.classes.clsCopy &&
                           nvVideoDecodeSupported(gpu.arch, gpu.classes.clsNvdec, kNVVideoCodecH264);
    const bool canEncode = gpu.nvencEngineCount && nvVideoImplementedEncodeMask(gpu.arch, gpu.classes.clsNvenc);
    if (!canDecode && !canEncode)
        return nullptr;
    auto *context = OSTypeAlloc(NVVideoContext);
    if (context)
        context->_accel = accel;
    return context;
}

void NVVideoContext::releaseSession() {
    if (_session) {
        _session->destroy();
        IOFree(_session, sizeof(NVVideoSession));
        _session = nullptr;
    }
}

void NVVideoContext::free() {
    releaseSession();
    super::free();
}

void NVVideoContext::contextStop() {
    releaseSession();
    super::contextStop();
}

void NVVideoContext::processSidebandToken(IOAccelCommandStreamInfo &info) {
    const auto token = accelField<uint16_t>(&info, 0x20);
    if (token != kNVVideoDecodeH264 &&
        token != kNVVideoRetireH264 &&
        token != kNVVideoEncode &&
        token != kNVVideoEncodeRetire) {
        super::processSidebandToken(info);
        return;
    }
    NVVideoDecode request {};
    if (accelField<uint16_t>(&info, 0x22) != 2U + sizeof(request) / 4 || accelField<uint32_t>(&info, 0x24) != 0) {
        setContextError(static_cast<uint32_t>(kIOReturnBadArgument));
        return;
    }
    memcpy(&request, accelField<const void *>(&info, 0x28), sizeof(request));
    IOReturn rc = kIOReturnBadArgument;
    if (token == kNVVideoEncode || token == kNVVideoEncodeRetire) {
        rc = encode(request, token == kNVVideoEncodeRetire);
    } else if (token == kNVVideoDecodeH264) {
        rc = decode(request);
    } else {
        auto *slots = accelField<IOAccelEvent *>(this, 0x6a8);
        if (_session &&
            !_session->encoding &&
            slots &&
            request.fenceIndex < accelField<uint32_t>(this, 0x6d8) / sizeof(IOAccelEvent))
            rc = _session->retire(request.fenceIndex, slots);
    }
    if (rc != kIOReturnSuccess)
        setContextError(static_cast<uint32_t>(rc));
}

void NVVideoContext::discardSidebandToken(IOAccelCommandStreamInfo &info) {
    const auto token = accelField<uint16_t>(&info, 0x20);
    if (token != kNVVideoDecodeH264 &&
        token != kNVVideoRetireH264 &&
        token != kNVVideoEncode &&
        token != kNVVideoEncodeRetire)
        super::discardSidebandToken(info);
}

IOReturn NVVideoContext::decode(const NVVideoDecode &request) {
    auto *task = OSDynamicCast(NVTask, getGPUTask());
    auto *events = _accel->getEventMachine();
    auto *slots = accelField<IOAccelEvent *>(this, 0x6a8);
    if (!task || !task->getRmVASpace() || !events || !slots || (_session && (_session->failed || _session->encoding)))
        return kIOReturnNotReady;
    const uint32_t codec = request.codec;
    if (!_accel->getGpuInfo().nvdecEngineCount ||
        !_accel->getGpuInfo().classes.clsCopy ||
        !nvVideoSingleCodec(codec) ||
        !(codec & kNVVideoImplementedDecode) ||
        !nvVideoDecodeSupported(_accel->getGpuInfo().arch, _accel->getGpuInfo().classes.clsNvdec, codec) ||
        request.reserved)
        return kIOReturnBadArgument;
    const size_t headerBytes = codec == kNVVideoCodecVP9    ? sizeof(NVVP9Picture)
                               : codec == kNVVideoCodecHEVC ? sizeof(NVHEVCPicture)
                                                            : sizeof(NVH264Picture);
    if (request.fenceIndex >= kNVVideoDepth ||
        request.fenceIndex >= accelField<uint32_t>(this, 0x6d8) / sizeof(IOAccelEvent) ||
        request.inputBytes <= headerBytes ||
        request.inputBytes > headerBytes + kNVVideoMaxStream ||
        (request.inputOffset & 4095U))
        return kIOReturnBadArgument;

    void *object = nullptr;
    NVVideoResource input;
    if (!lookupResource(request.inputResource, &object) ||
        !object ||
        accelField<uint8_t>(object, 0x14) != 0 ||
        !input.prepare(static_cast<IOAccelResource2 *>(object), task))
        return kIOReturnBadArgument;

    NVVideoResource planes[2];
    IOAccelResource2 *store = nullptr;
    for (unsigned i = 0; i < 2; i++) {
        if (!lookupResource(i ? request.chromaResource : request.lumaResource, &object) ||
            !object ||
            accelField<uint8_t>(object, 0x14) != 0x82U ||
            accelField<uint32_t>(object, 0xf8) != i)
            return kIOReturnBadArgument;
        auto *res = static_cast<IOAccelResource2 *>(object);
        auto *backing = NVResource::resolveStorageResource(res);
        if (!backing ||
            (store && store != backing) ||
            accelField<uint8_t>(backing, 0x14) != 0x80U ||
            !planes[i].prepare(res, task))
            return kIOReturnBadArgument;
        store = backing;
    }
    auto *cache = accelField<void *>(store, 0xe0);
    const auto *surface = cache ? accelField<const IOSurface *>(cache, 0x10) : nullptr;
    if (!surface ||
        surface->getPlaneCount() != 2 ||
        (codec == kNVVideoCodecH264 && surface->getPixelFormat() != '420v') ||
        planes[0].memory() != planes[1].memory() ||
        planes[0].memory() == input.memory())
        return kIOReturnBadArgument;

    if (!_session) {
        _session = static_cast<NVVideoSession *>(IOMallocZero(sizeof(NVVideoSession)));
        if (!_session)
            return kIOReturnNoMemory;
        _session->codec = codec;
        if (!_session->init(_accel)) {
            _session->stop();
            return kIOReturnNoResources;
        }
    }
    if (_session->codec != codec)
        return kIOReturnBadArgument;
    auto &s = *_session;
    if (s.generation != s.resetGeneration()) {
        s.stop();
        return kIOReturnAborted;
    }
    if (request.fenceIndex != s.frame % kNVVideoDepth || s.frame - s.retired >= kNVVideoDepth)
        return kIOReturnBadArgument;
    auto &job = s.queue[request.fenceIndex];
    NVPagingTexBlitDesc blits[2] {};
    NVVideoPlaneGeometry geometry {};
    if (!s.load(request, input, job.upload))
        return kIOReturnBadArgument;
    if (codec == kNVVideoCodecHEVC || codec == kNVVideoCodecVP9) {
        const bool vp9 = codec == kNVVideoCodecVP9;
        const uint32_t format = surface->getPixelFormat();
        const bool deep = (vp9 ? s.vp9Depth : s.hevc.bitDepth) > 8;
        const size_t width = surface->getWidth(), height = surface->getHeight();
        const uint32_t frameWidth = vp9 ? s.vp9Frame.width : s.hevc.width;
        const uint32_t frameHeight = vp9 ? s.vp9Frame.height : s.hevc.height;
        const uint32_t slot = s.currentSlot();
        const uint32_t bps = vp9 ? s.vp9Layout.bps : s.hevcLayout.bps;
        const uint32_t pitch = vp9 ? s.vp9Layout.pitch : s.hevcLayout.pitch;
        const uint64_t stride = vp9 ? s.vp9Layout.stride : s.hevcLayout.stride;
        const uint64_t lumaBytes = vp9 ? s.vp9Layout.lumaBytes : s.hevcLayout.lumaBytes;
        const uint32_t alignedH = vp9 ? s.vp9Layout.alignedH : s.hevcLayout.alignedH;
        if ((deep ? (format != 'x420' && format != 'xf20') : (format != '420v' && format != '420f')) ||
            width < 16 ||
            height < 16 ||
            width > kNVHEVCMaxDimension ||
            height > kNVHEVCMaxDimension)
            return kIOReturnBadArgument;
        geometry.surfaceWidth = static_cast<uint32_t>(width);
        geometry.surfaceHeight = static_cast<uint32_t>(height);
        geometry.copyWidth = width < frameWidth ? static_cast<uint32_t>(width) : frameWidth;
        geometry.copyHeight = height < frameHeight ? static_cast<uint32_t>(height) : frameHeight;
        geometry.bps = bps;
        geometry.tiledPitch = pitch;
        geometry.tiledOffset[0] = slot * stride;
        geometry.tiledOffset[1] = slot * stride + lumaBytes;
        geometry.tiledHeight[0] = alignedH;
        geometry.tiledHeight[1] = alignedH >> 1;
    } else {
        if (surface->getWidth() != s.picture.width || surface->getHeight() != s.picture.height)
            return kIOReturnBadArgument;
        geometry.surfaceWidth = geometry.copyWidth = s.picture.width;
        geometry.surfaceHeight = geometry.copyHeight = s.picture.height;
        geometry.bps = 1;
        geometry.tiledPitch = s.layout.pitch;
        for (unsigned i = 0; i < 2; i++) {
            geometry.tiledOffset[i] = s.picture.slot * s.layout.stride + i * s.layout.luma;
            geometry.tiledHeight[i] = (16U * s.picture.heightMB) >> i;
        }
    }
    if (!planes[0].plane(surface, 0, geometry, blits[0]) ||
        !planes[1].plane(surface, 1, geometry, blits[1]) ||
        surface->getPlaneOffset(0) + surface->getPlaneSize(0) > surface->getPlaneOffset(1))
        return kIOReturnBadArgument;

    const uint64_t bytes =
        blits[1].linearOffsetBytes + static_cast<uint64_t>(blits[1].linearRowPitch) * blits[1].heightEl;
    job.output = s.outputFor(planes[0].memory(), bytes);
    IOReturn rc = job.output ? s.submitDecode(job.upload) : kIOReturnNoResources;
    if (rc == kIOReturnSuccess)
        rc = s.transfer(planes, job, blits);
    if (rc == kIOReturnSuccess) {
        auto &event = accelField<IOAccelEvent>(this, 0x5d0);
        s.copy->setEventStamp(&event);
        events->copyEvent(&event, &slots[request.fenceIndex]);
    } else {
        // Stop both readers before releasing a mapping after a partial submission.
        s.stop();
    }
    return rc;
}

IOReturn NVVideoContext::encode(const NVVideoDecode &request, bool retire) {
    auto *task = OSDynamicCast(NVTask, getGPUTask());
    auto *events = _accel->getEventMachine();
    auto *slots = accelField<IOAccelEvent *>(this, 0x6a8);
    const auto &gpu = _accel->getGpuInfo();
    if (!task ||
        !task->getRmVASpace() ||
        !events ||
        !slots ||
        !gpu.nvencEngineCount ||
        request.fenceIndex >= accelField<uint32_t>(this, 0x6d8) / sizeof(IOAccelEvent) ||
        (_session && (_session->failed || !_session->encoding || request.codec != _session->codec)) ||
        !nvEncodeEnvelope(request,
                          nvVideoImplementedEncodeMask(gpu.arch, gpu.classes.clsNvenc),
                          _session ? _session->retired : 0,
                          retire))
        return kIOReturnBadArgument;
    if (_session && _session->generation != _session->resetGeneration()) {
        _session->stop();
        return kIOReturnAborted;
    }
    void *object = nullptr;
    NVVideoResource buffer;
    if (!lookupResource(request.inputResource, &object) ||
        !object ||
        accelField<uint8_t>(object, 0x14) != 0 ||
        !buffer.prepare(static_cast<IOAccelResource2 *>(object), task))
        return kIOReturnBadArgument;
    if (retire) {
        if (!_session)
            return kIOReturnBadArgument;
        const auto rc = _session->finishEncode(buffer, request.inputBytes);
        if (rc == kIOReturnSuccess)
            events->initEvent(&slots[request.fenceIndex]);
        else if (rc == kIOReturnIOError)
            _session->stop();
        return rc;
    }
    if (_session && _session->frame != _session->retired)
        return kIOReturnBusy;
    NVEncodePicture picture {};
    auto *mapping = buffer.mapBytes(sizeof(picture), false);
    if (!mapping)
        return kIOReturnBadArgument;
    memcpy(&picture, reinterpret_cast<const void *>(mapping->getVirtualAddress()), sizeof(picture));
    mapping->release();
    if (!nvEncodeValidate(picture, request.codec, _session ? _session->frame : 0,
                          _session ? &_session->enc : nullptr, gpu.classes.clsNvenc))
        return kIOReturnBadArgument;
    NVVideoResource planes[2];
    IOAccelResource2 *store = nullptr;
    for (unsigned i = 0; i < 2; ++i) {
        if (!lookupResource(i ? request.chromaResource : request.lumaResource, &object) ||
            !object ||
            accelField<uint8_t>(object, 0x14) != 0x82U ||
            accelField<uint32_t>(object, 0xf8) != i)
            return kIOReturnBadArgument;
        auto *res = static_cast<IOAccelResource2 *>(object);
        auto *backing = NVResource::resolveStorageResource(res);
        if (!backing ||
            (store && store != backing) ||
            accelField<uint8_t>(backing, 0x14) != 0x80U ||
            !planes[i].prepare(res, task))
            return kIOReturnBadArgument;
        store = backing;
    }
    auto *cache = accelField<void *>(store, 0xe0);
    const auto *surface = cache ? accelField<const IOSurface *>(cache, 0x10) : nullptr;
    if (!surface ||
        surface->getPlaneCount() != 2 ||
        surface->getWidth() != picture.width ||
        surface->getHeight() != picture.height ||
        planes[0].memory() != planes[1].memory() ||
        planes[0].memory() == buffer.memory() ||
        surface->getAllocSize() > (256U << 20))
        return kIOReturnBadArgument;
    const auto format = surface->getPixelFormat();
    if (picture.depth == 10 ? (format != 'x420' && format != 'xf20') : (format != '420v' && format != '420f'))
        return kIOReturnBadArgument;
    NVVideoPlaneGeometry g {};
    g.surfaceWidth = g.copyWidth = picture.width;
    g.surfaceHeight = g.copyHeight = picture.height;
    g.bps = picture.depth == 10 ? 2 : 1;
    NVPagingTexBlitDesc blits[2] {};
    if (!planes[0].plane(surface, 0, g, blits[0]) ||
        !planes[1].plane(surface, 1, g, blits[1]) ||
        surface->getPlaneOffset(0) + surface->getPlaneSize(0) > surface->getPlaneOffset(1) ||
        blits[1].linearOffsetBytes > (256U << 20))
        return kIOReturnBadArgument;
    if (!_session) {
        _session = static_cast<NVVideoSession *>(IOMallocZero(sizeof(NVVideoSession)));
        if (!_session)
            return kIOReturnNoMemory;
        _session->codec = request.codec;
        _session->encoding = true;
        if (!_session->init(_accel)) {
            _session->stop();
            return kIOReturnNoResources;
        }
    }
    _session->enc = picture;
    const auto rc = _session->submitEncode(planes[0], blits);
    if (rc == kIOReturnSuccess) {
        auto &event = accelField<IOAccelEvent>(this, 0x5d0);
        _session->decode->setEventStamp(&event);
        events->copyEvent(&event, &slots[request.fenceIndex]);
    } else {
        _session->stop();
    }
    return rc;
}
