//
// NVAppleAVD.cpp
// NVGeForce
//
// Native AppleAVD AV1-only VideoToolbox bridge backed by NVIDIA NVDEC (0xC7B0/0xC9B0+).
//

#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>

#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVCommandQueue.hpp"
#include "NVGeForce/NVVideoAV1Decode.hpp"
#include "NVGeForce/NVVideoCapabilities.hpp"
#include "NVGeForce/NVVideoRegistry.hpp"
#include "NVGeForce/NVVideoSession.hpp"

namespace {

static IOSurfaceRoot *copyIOSurfaceRoot() {
    OSDictionary *matching = IOService::serviceMatching("IOSurfaceRoot");
    if (!matching)
        return nullptr;
    OSIterator *iter = IOService::getMatchingServices(matching);
    matching->release();
    if (!iter)
        return nullptr;
    IOSurfaceRoot *root = nullptr;
    if (OSObject *obj = iter->getNextObject()) {
        if (auto *svc = OSDynamicCast(IOService, obj)) {
            svc->retain();
            root = static_cast<IOSurfaceRoot *>(svc);
        }
    }
    iter->release();
    return root;
}

class NVAv1AvdSession final : public NVVideoSession {
    NVVideoBuffer upload {};
    NVAV1Layout layout {};
    NVAV1Tracker tracker {};
    NVAV1Tracker nextTracker {};
    NVAV1Frame frame {};
    NVAV1Plan plan {};
    NVAV1GrainScratch grainScratch {};
    uint16_t sessionW = 0;
    uint16_t sessionH = 0;
    uint8_t sessionDepth = 0;

    ~NVAv1AvdSession() override { upload.reset(); }

public:
    NVAv1AvdSession() { tracker.reset(); }

    bool open(NVAccelerator *owner) { return init(owner, NVRM_ENGINE_NVDEC, kNVVideoCodecAV1); }
    void closeSession() { close(); }
    bool isStale() const { return failed || !accel || resetGeneration() != generation; }

    // Advance AV1 DPB tracker for show_existing_frame (cmdStatus == 0x33) without touching NVDEC or any IOSurface.
    // AppleVideoDecoder already queued the existing frame from ref_frame_map[] and released scratch buffers.
    bool commitShowExisting(task_t clientTask, uint64_t bitstreamVA, uint32_t bitstreamLen) {
        if (!dpb.address() || !bitstreamVA || !bitstreamLen || bitstreamLen > kNVAV1MaxStream)
            return true;
        if (isStale())
            return false;

        const uint32_t padded = ((bitstreamLen + 255U) & ~255U) + 64U;
        const uint32_t allocSz = (static_cast<uint32_t>(sizeof(NVVideoAv1Upload)) + padded + 4095U) & ~4095U;
        if (allocSz > upload.length()) {
            if (!upload.allocate(accel, vas, allocSz, false))
                return false;
        }

        auto *stream = static_cast<uint8_t *>(upload.bytes()) + sizeof(NVVideoAv1Upload);
        IOMemoryDescriptor *bsMd = IOMemoryDescriptor::withAddressRange(bitstreamVA, bitstreamLen, kIODirectionOut, clientTask);
        if (!bsMd)
            return false;
        bool readOk = false;
        if (bsMd->prepare(kIODirectionOut) == kIOReturnSuccess) {
            readOk = (bsMd->readBytes(0, stream, bitstreamLen) == bitstreamLen);
            bsMd->complete(kIODirectionOut);
        }
        bsMd->release();
        if (!readOk)
            return false;

        NVAV1Picture pic {};
        pic.sessionWidth = sessionW;
        pic.sessionHeight = sessionH;
        pic.bitDepth = sessionDepth;
        pic.flags = kNVAV1FlagApplyFilmGrain;
        pic.streamBytes = bitstreamLen;
        const NVAV1Admit admitSession {sessionW, sessionH, sessionDepth, 1U};
        uint32_t tileBytes = 0;
        if (nextTracker.admit(pic, stream, bitstreamLen, tracker, admitSession, frame, plan, tileBytes) &&
            frame.showExistingFrame) {
            tracker = nextTracker;
        }
        return true;
    }

    bool decodeObuFrame(task_t clientTask,
                        uint64_t bitstreamVA,
                        uint32_t bitstreamLen,
                        IOSurface *dstSurf,
                        uint16_t hintW,
                        uint16_t hintH,
                        uint8_t hintDepth) {
        if (!accel || !engine || !copy || !dstSurf || !bitstreamVA || !bitstreamLen || bitstreamLen > kNVAV1MaxStream)
            return false;
        if (isStale())
            return false;

        const uint32_t padded = ((bitstreamLen + 255U) & ~255U) + 64U;
        const uint32_t allocSz = (static_cast<uint32_t>(sizeof(NVVideoAv1Upload)) + padded + 4095U) & ~4095U;
        if (allocSz > upload.length()) {
            if (!upload.allocate(accel, vas, allocSz, false))
                return false;
        }

        auto *stream = static_cast<uint8_t *>(upload.bytes()) + sizeof(NVVideoAv1Upload);
        IOMemoryDescriptor *bsMd = IOMemoryDescriptor::withAddressRange(bitstreamVA, bitstreamLen, kIODirectionOut, clientTask);
        if (!bsMd)
            return false;
        bool readOk = false;
        if (bsMd->prepare(kIODirectionOut) == kIOReturnSuccess) {
            readOk = (bsMd->readBytes(0, stream, bitstreamLen) == bitstreamLen);
            bsMd->complete(kIODirectionOut);
        }
        bsMd->release();
        if (!readOk)
            return false;
        memset(stream + bitstreamLen, 0, padded - bitstreamLen);

        NVAV1SeqHeader peekSeq {};
        const bool hasSeq = NVAV1Tracker::peekSequenceHeader(stream, bitstreamLen, peekSeq);
        uint16_t wantW = sessionW;
        uint16_t wantH = sessionH;
        uint8_t wantDepth = sessionDepth;
        if (hasSeq) {
            wantW = static_cast<uint16_t>(peekSeq.maxWidth);
            wantH = static_cast<uint16_t>(peekSeq.maxHeight);
            wantDepth = peekSeq.bitDepth;
        } else if (!dpb.address()) {
            // Cannot decode first AV1 frame without a Sequence Header OBU.
            return false;
        }
        (void)hintW;
        (void)hintH;
        (void)hintDepth;

        if (!dpb.address() || wantW != sessionW || wantH != sessionH || wantDepth != sessionDepth) {
            if (dpb.address()) {
                dpb.reset();
                tracker.reset();
            }
            if (!layout.derive(wantW, wantH, wantDepth))
                return false;
            sessionW = wantW;
            sessionH = wantH;
            sessionDepth = wantDepth;
        }

        NVAV1Picture pic {};
        pic.sessionWidth = sessionW;
        pic.sessionHeight = sessionH;
        pic.width = 0;
        pic.height = 0;
        pic.profile = 0;
        pic.bitDepth = sessionDepth;
        pic.flags = kNVAV1FlagApplyFilmGrain;
        pic.streamBytes = bitstreamLen;

        const NVAV1Admit admitSession {sessionW, sessionH, sessionDepth, 1U};
        uint32_t tileBytes = 0;
        if (!nextTracker.admit(pic, stream, bitstreamLen, tracker, admitSession, frame, plan, tileBytes))
            return false;

        // Validate destination IOSurface and build 2-plane Copy Engine blit descriptors.
        const uint32_t surfW = static_cast<uint32_t>(dstSurf->getWidth());
        const uint32_t surfH = static_cast<uint32_t>(dstSurf->getHeight());
        const uint32_t pixFmt = dstSurf->getPixelFormat();
        const bool fmtOk = (sessionDepth > 8) ? (pixFmt == 'x420' || pixFmt == 'xf20')
                                              : (pixFmt == '420v' || pixFmt == '420f');
        if (!fmtOk || dstSurf->getPlaneCount() != 2U || surfW < 16U || surfH < 16U) {
            IOLog("AppleAVD: unsupported dst surface fmt=0x%08x planes=%u %ux%u depth=%u\n",
                  pixFmt, static_cast<unsigned>(dstSurf->getPlaneCount()), surfW, surfH, sessionDepth);
            return false;
        }

        IOMemoryDescriptor *surfMd = dstSurf->getMemoryDescriptor();
        if (!surfMd)
            return false;
        const uint64_t mdLen = surfMd->getLength();
        const size_t base = dstSurf->getClientAlignedOffset();
        const size_t allocSize = dstSurf->getAllocSize();
        const uint32_t copyW = surfW < plan.outputWidth ? surfW : plan.outputWidth;
        const uint32_t copyH = surfH < plan.outputHeight ? surfH : plan.outputHeight;
        if (!copyW || !copyH)
            return false;

        NVPagingTexBlitDesc blits[2] {};
        uint64_t copyEnd = 0;
        for (unsigned i = 0; i < 2U; ++i) {
            const size_t pOff = dstSurf->getPlaneOffset(i);
            const size_t pSize = dstSurf->getPlaneSize(i);
            const size_t pPitch = dstSurf->getPlaneBytesPerRow(i);
            const uint32_t elemBytes = layout.bps << i;
            const uint32_t pCopyW = (copyW + i) >> i;
            const uint32_t pCopyH = (copyH + i) >> i;
            if (dstSurf->getPlaneBytesPerElement(i) != elemBytes ||
                !pPitch ||
                pPitch < static_cast<uint64_t>(pCopyW) * elemBytes ||
                pPitch > UINT32_MAX ||
                pCopyH > pSize / pPitch ||
                pOff > allocSize ||
                pSize > allocSize - pOff ||
                base > mdLen ||
                pOff > mdLen - base ||
                pSize > mdLen - base - pOff) {
                IOLog("AppleAVD: invalid dst plane %u bpe=%zu(want %u) pitch=%zu off=%zu sz=%zu base=%zu alloc=%zu mdLen=%llu\n",
                      i, dstSurf->getPlaneBytesPerElement(i), elemBytes, pPitch, pOff, pSize, base, allocSize,
                      static_cast<unsigned long long>(mdLen));
                return false;
            }
            auto &d = blits[i];
            d.linearOffsetBytes = base + pOff;
            d.linearRowPitch = static_cast<uint32_t>(pPitch);
            d.tiledOffsetBytes = static_cast<uint64_t>(plan.outputSlot) * layout.stride + (i ? layout.lumaBytes : 0ULL);
            d.tiledRowPitch = layout.pitch;
            d.tiledFullWidthBytes = layout.pitch;
            d.tiledFullHeightEl = layout.alignedH >> i;
            d.tiledDepthEl = 1U;
            d.lineBytes = pCopyW * elemBytes;
            d.heightEl = pCopyH;
            d.yLog2 = 1U;
            d.blackwellGobKind = static_cast<uint8_t>(elemBytes == 1U ? 1U : elemBytes == 2U ? 2U : 0U);
            const uint64_t planeEnd = d.linearOffsetBytes + static_cast<uint64_t>(d.linearRowPitch) * d.heightEl;
            if (planeEnd > copyEnd)
                copyEnd = planeEnd;
        }

        const uint64_t mapBytes = (copyEnd + 4095ULL) & ~4095ULL;
        const uint32_t pageCount = static_cast<uint32_t>(mapBytes >> 12);
        if (!pageCount || copyEnd > mdLen || pageCount > (64U * 1024U)) {
            IOLog("AppleAVD: dst bounds fail copyEnd=%llu mdLen=%llu pages=%u\n",
                  static_cast<unsigned long long>(copyEnd), static_cast<unsigned long long>(mdLen), pageCount);
            return false;
        }

        // Clear VRAM DPB on first frame (or after dynamic resolution resize).
        vendevtBarrierRec nvdecBarrier {};
        if (!dpb.address()) {
            if (clearVram(layout.bytes, nvdecBarrier) != kIOReturnSuccess)
                return false;
        }

        // Submit NVDEC 0xC9B0 AV1 decode unless show_existing_frame.
        vendevtBarrierRec ceBarrier {};
        auto *buffer = static_cast<NVVideoAv1Upload *>(upload.bytes());
        if (!plan.showExisting) {
            if (tileBytes < padded)
                memset(stream + tileBytes, 0, padded - tileBytes);
            buffer->pack(frame, nextTracker.state(), plan, layout, tileBytes, grainScratch);
            const uint32_t words = buffer->encode(
                plan, layout, upload.address(), upload.address() + sizeof(NVVideoAv1Upload), dpb.address());
            if (!words)
                return false;
            const NVGpfifoWireEntry entry {upload.address() + offsetof(NVVideoAv1Upload, commands), words, 1U};
            uint32_t nvdecStamp = 0;
            if (submit(entry, nvdecBarrier, &nvdecStamp) != kIOReturnSuccess)
                return false;
            ceBarrier.count = 1U;
            ceBarrier.entries[0] = vendevtBarrierEntry {engine->getStampIndex(), nvdecStamp};
        }

        // Pin destination IOSurface pages into this session's GPU VA space and detile-copy via Copy Engine.
        if (surfMd->prepare(kIODirectionInOut) != kIOReturnSuccess)
            return false;
        IODMACommand *dmaCmd = accel->createIODMACommand();
        if (!dmaCmd || dmaCmd->setMemoryDescriptor(surfMd, true) != kIOReturnSuccess) {
            OSSafeReleaseNULL(dmaCmd);
            surfMd->complete(kIODirectionInOut);
            return false;
        }
        auto *pages = static_cast<uint64_t *>(IOMalloc(sizeof(uint64_t) * pageCount));
        if (!pages) {
            dmaCmd->clearMemoryDescriptor(true);
            dmaCmd->release();
            surfMd->complete(kIODirectionInOut);
            return false;
        }
        uint64_t dmaOff = 0;
        uint32_t rem = pageCount;
        uint64_t *dstPage = pages;
        bool segOk = true;
        IODMACommand::Segment64 segs[16];
        while (rem) {
            UInt64 nextOff = dmaOff;
            UInt32 nSeg = rem < 16U ? rem : 16U;
            if (dmaCmd->gen64IOVMSegments(&nextOff, segs, &nSeg) != kIOReturnSuccess ||
                !nSeg || nSeg > 16U || nextOff <= dmaOff) {
                segOk = false;
                break;
            }
            for (UInt32 i = 0; i < nSeg && rem; ++i) {
                if (!segs[i].fIOVMAddr || !segs[i].fLength) {
                    segOk = false;
                    break;
                }
                const uint64_t avail = (segs[i].fLength + 4095ULL) >> 12;
                if ((segs[i].fLength & 4095ULL) && avail < rem) {
                    segOk = false;
                    break;
                }
                const uint32_t take = avail < rem ? static_cast<uint32_t>(avail) : rem;
                const uint64_t baseAddr = segs[i].fIOVMAddr & ~4095ULL;
                for (uint32_t j = 0; j < take; ++j)
                    *dstPage++ = baseAddr + (static_cast<uint64_t>(j) << 12);
                dmaOff += static_cast<uint64_t>(take) << 12;
                rem -= take;
                if (segs[i].fLength & 4095ULL)
                    break;
            }
            if (!segOk)
                break;
        }

        auto *rm = accel->getRmAdapter();
        NVRMMemoryHandle *surfRm = nullptr;
        IOReturn importRc = kIOReturnError;
        if (segOk) {
            importRc = nvrm_kpi_import_phys_memory_owned(
                rm, pages, pageCount, NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED | NVRM_MEM_FLAG_GPU_CACHED, &surfRm);
        } else {
            IOFree(pages, sizeof(uint64_t) * pageCount);
        }

        uint64_t surfGpuVa = 0;
        bool copyOk = false;
        if (importRc == kIOReturnSuccess && surfRm != nullptr) {
            if (nvrm_kpi_map_gpu_va(rm, vas, surfRm, 0, 0, mapBytes, 0, &surfGpuVa) == kIOReturnSuccess && surfGpuVa) {
                copy->incrementStamp();
                vendevtCommandRec ceStamp {};
                copy->writeStampCommand(nullptr, &ceStamp);
                const IOReturn rc = copy->emitPagingCopyTexture(
                    surfGpuVa, dpb.address(), blits, 2U, false, true, ceBarrier.count ? &ceBarrier : nullptr, &ceStamp);
                if (rc == kIOReturnSuccess) {
                    copyOk = (copy->waitForStampValue(ceStamp.value) == kIOReturnSuccess);
                } else {
                    copy->abortUnsentStamp(ceStamp.value);
                }
                nvrm_kpi_unmap_gpu_va(rm, vas, surfRm, surfGpuVa);
            }
            nvrm_kpi_free_memory(rm, surfRm);
        }

        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        surfMd->complete(kIODirectionInOut);

        if (!copyOk)
            return false;

        const auto *vbuf = static_cast<const volatile NVVideoAv1Upload *>(upload.bytes());
        const bool hwOk = plan.showExisting ||
                          (vbuf->completed == 1U &&
                           vbuf->status.error_status == 0U &&
                           vbuf->status.slice_header_error_code == 0U);
        if (!hwOk) {
            IOLog("AppleAVD: NVDEC AV1 frame error comp=%u err=0x%x slErr=0x%x\n",
                  static_cast<unsigned>(vbuf->completed),
                  static_cast<unsigned>(vbuf->status.error_status),
                  static_cast<unsigned>(vbuf->status.slice_header_error_code));
            return false;
        }

        tracker = nextTracker;
        return true;
    }
};

} // namespace

class AppleAVD : public IOService {
    OSDeclareDefaultStructors(AppleAVD);
    NVAccelerator *_accel = nullptr;
    IOSurfaceRoot *_surfaceRoot = nullptr;

public:
    NVAccelerator *accelerator() const { return _accel; }
    IOSurfaceRoot *surfaceRoot() const { return _surfaceRoot; }

    bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    IOReturn newUserClient(task_t owningTask,
                           void *securityID,
                           UInt32 type,
                           OSDictionary *properties,
                           IOUserClient **handler) APPLE_KEXT_OVERRIDE;
};

class AppleAVDUserClient : public IOUserClient {
    OSDeclareDefaultStructors(AppleAVDUserClient);

    struct AvdMemMapping {
        uint32_t id;
        uint32_t devHandle;
        uint32_t surfaceID;
        uint32_t memType;
        uint32_t mapFlags;
        uint32_t size;
        uint64_t userVA;
        uint64_t iova;
        IOBufferMemoryDescriptor *kernBuf;
        IOMemoryMap *userMap;
        bool active;
    };
    static constexpr uint32_t kMaxMappings = 256;

    void releaseMapping(AvdMemMapping &m) {
        OSSafeReleaseNULL(m.userMap);
        OSSafeReleaseNULL(m.kernBuf);
        m.active = false;
    }

    void releaseAllMappings() {
        for (uint32_t i = 0; i < kMaxMappings; ++i)
            releaseMapping(_mappings[i]);
        OSSafeReleaseNULL(_sel0ScratchMap);
        OSSafeReleaseNULL(_sel0ScratchBuf);
        _sel0ScratchVA = 0;
        _pendingOutputSurfID = 0;
    }

    void closeAv1Session() {
        if (_av1Session) {
            _av1Session->closeSession();
            _av1Session = nullptr;
        }
    }

    uint64_t ensureSel0Scratch(uint32_t sz = 393216U) {
        if (_sel0ScratchVA) {
            if (_sel0ScratchBuf) {
                if (void *kp = _sel0ScratchBuf->getBytesNoCopy())
                    memset(kp, 0, _sel0ScratchBuf->getLength());
            }
            return _sel0ScratchVA;
        }
        if (!_task)
            return 0;
        _sel0ScratchBuf = IOBufferMemoryDescriptor::inTaskWithOptions(
            kernel_task, kIODirectionInOut | kIOMemoryKernelUserShared, sz, 4096);
        if (!_sel0ScratchBuf)
            return 0;
        if (void *kp = _sel0ScratchBuf->getBytesNoCopy())
            memset(kp, 0, sz);
        _sel0ScratchMap = _sel0ScratchBuf->createMappingInTask(_task, 0, kIOMapAnywhere);
        if (!_sel0ScratchMap) {
            OSSafeReleaseNULL(_sel0ScratchBuf);
            return 0;
        }
        _sel0ScratchVA = _sel0ScratchMap->getAddress();
        return _sel0ScratchVA;
    }

    IOLock *_lock = nullptr;
    task_t _task = nullptr;
    AppleAVD *_provider = nullptr;
    UInt32 _type = 0;
    io_user_reference_t _asyncRef[kOSAsyncRef64Count] {};
    bool _hasAsyncRef = false;
    uint16_t _hintW = 0;
    uint16_t _hintH = 0;
    uint8_t _hintDepth = 8;
    uint32_t _nextMemId = 1;
    uint32_t _pendingOutputSurfID = 0;
    NVAv1AvdSession *_av1Session = nullptr;
    IOBufferMemoryDescriptor *_sel0ScratchBuf = nullptr;
    IOMemoryMap *_sel0ScratchMap = nullptr;
    uint64_t _sel0ScratchVA = 0;
    AvdMemMapping _mappings[kMaxMappings] {};
    uint8_t _cmdIn[3072] {};

public:
    bool initWithTask(task_t owningTask,
                      void *securityToken,
                      UInt32 type,
                      OSDictionary *properties) APPLE_KEXT_OVERRIDE;
    bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    void free() APPLE_KEXT_OVERRIDE;
    IOReturn clientClose() APPLE_KEXT_OVERRIDE;
    IOReturn externalMethod(uint32_t selector,
                            IOExternalMethodArguments *arguments,
                            IOExternalMethodDispatch *dispatch,
                            OSObject *target,
                            void *reference) APPLE_KEXT_OVERRIDE;
};

OSDefineMetaClassAndStructors(AppleAVD, IOService);
OSDefineMetaClassAndStructors(AppleAVDUserClient, IOUserClient);

static OSDictionary *makeAv1Caps() {
    OSDictionary *root = OSDictionary::withCapacity(3);
    OSArray *profiles = OSArray::withCapacity(1);
    OSDictionary *details = OSDictionary::withCapacity(1);
    OSDictionary *levelDict = OSDictionary::withCapacity(1);
    OSNumber *prof0 = OSNumber::withNumber(0ULL, 32);
    OSNumber *maxLevel = OSNumber::withNumber(17ULL, 32);
    OSNumber *rating = OSNumber::withNumber(400ULL, 32);
    bool ok = root && profiles && details && levelDict && prof0 && maxLevel && rating &&
              profiles->setObject(prof0) &&
              levelDict->setObject("VTMaxDecodeLevel", maxLevel) &&
              details->setObject("0", levelDict) &&
              root->setObject("VTSupportedProfileArray", profiles) &&
              root->setObject("VTPerProfileDetails", details) &&
              root->setObject("VTRating", rating);
    OSSafeReleaseNULL(rating);
    OSSafeReleaseNULL(maxLevel);
    OSSafeReleaseNULL(prof0);
    OSSafeReleaseNULL(levelDict);
    OSSafeReleaseNULL(details);
    OSSafeReleaseNULL(profiles);
    if (!ok)
        OSSafeReleaseNULL(root);
    return root;
}

bool AppleAVD::start(IOService *provider) {
    if (!IOService::start(provider))
        return false;
    _accel = OSDynamicCast(NVAccelerator, provider);
    if (!_accel)
        return false;
    _surfaceRoot = copyIOSurfaceRoot();
    setProperty("IOUserClientClass", "AppleAVDUserClient");
    setProperty("AVCSupported", 0xFFFFFFFFULL, 32);
    if (OSDictionary *caps = makeAv1Caps()) {
        setProperty("IOAVDAV1DecodeCapabilities", caps);
        caps->release();
    }
    registerService();
    IOLog("AppleAVD: published native AV1 VideoToolbox hardware decoder (surfaceRoot=%d)\n", _surfaceRoot ? 1 : 0);
    return true;
}

void AppleAVD::stop(IOService *provider) {
    OSSafeReleaseNULL(_surfaceRoot);
    _accel = nullptr;
    IOService::stop(provider);
}

IOReturn AppleAVD::newUserClient(task_t owningTask,
                                 void *securityID,
                                 UInt32 type,
                                 OSDictionary *properties,
                                 IOUserClient **handler) {
    if (!handler)
        return kIOReturnBadArgument;
    auto *uc = new AppleAVDUserClient();
    if (!uc)
        return kIOReturnNoMemory;
    if (!uc->initWithTask(owningTask, securityID, type, properties) || !uc->attach(this) || !uc->start(this)) {
        uc->detach(this);
        uc->release();
        return kIOReturnError;
    }
    *handler = uc;
    return kIOReturnSuccess;
}

bool AppleAVDUserClient::initWithTask(task_t owningTask,
                                      void *securityToken,
                                      UInt32 type,
                                      OSDictionary *properties) {
    if (!IOUserClient::initWithTask(owningTask, securityToken, type, properties))
        return false;
    _lock = IOLockAlloc();
    if (!_lock)
        return false;
    _task = owningTask;
    _type = type;
    return true;
}

bool AppleAVDUserClient::start(IOService *provider) {
    if (!IOUserClient::start(provider))
        return false;
    _provider = OSDynamicCast(AppleAVD, provider);
    return _provider != nullptr;
}

void AppleAVDUserClient::stop(IOService *provider) {
    if (_lock)
        IOLockLock(_lock);
    closeAv1Session();
    releaseAllMappings();
    _hasAsyncRef = false;
    _provider = nullptr;
    if (_lock)
        IOLockUnlock(_lock);
    IOUserClient::stop(provider);
}

void AppleAVDUserClient::free() {
    if (_lock) {
        IOLockFree(_lock);
        _lock = nullptr;
    }
    IOUserClient::free();
}

IOReturn AppleAVDUserClient::clientClose() {
    if (_lock)
        IOLockLock(_lock);
    _hasAsyncRef = false;
    closeAv1Session();
    releaseAllMappings();
    if (_lock)
        IOLockUnlock(_lock);
    terminate();
    return kIOReturnSuccess;
}

static void writeStructOut(IOExternalMethodArguments *args, const void *src, uint32_t len) {
    if (args->structureOutput && args->structureOutputSize >= len) {
        memcpy(args->structureOutput, src, len);
        args->structureOutputSize = len;
    } else if (args->structureOutputDescriptor &&
               args->structureOutputDescriptor->getLength() >= len) {
        args->structureOutputDescriptor->writeBytes(0, src, len);
    }
}

static void zeroStructOut(IOExternalMethodArguments *args, uint32_t outSize) {
    if (args->structureOutput && outSize > 0) {
        memset(args->structureOutput, 0, outSize);
        args->structureOutputSize = outSize;
    } else if (args->structureOutputDescriptor && outSize > 0) {
        uint8_t zeros[256] {};
        uint32_t pos = 0;
        while (pos < outSize) {
            const uint32_t chunk = (outSize - pos) < sizeof(zeros) ? (outSize - pos) : static_cast<uint32_t>(sizeof(zeros));
            args->structureOutputDescriptor->writeBytes(pos, zeros, chunk);
            pos += chunk;
        }
    }
}

static uint32_t readStructIn(IOExternalMethodArguments *args, void *dst, uint32_t cap) {
    uint32_t inSize = args->structureInputSize;
    if (args->structureInputDescriptor)
        inSize = static_cast<uint32_t>(args->structureInputDescriptor->getLength());
    const uint32_t n = inSize < cap ? inSize : cap;
    if (!n)
        return 0;
    if (args->structureInput)
        memcpy(dst, args->structureInput, n);
    else if (args->structureInputDescriptor)
        args->structureInputDescriptor->readBytes(0, dst, n);
    return n;
}

IOReturn AppleAVDUserClient::externalMethod(uint32_t selector,
                                            IOExternalMethodArguments *args,
                                            IOExternalMethodDispatch *,
                                            OSObject *,
                                            void *) {
    if (!args || !_lock)
        return kIOReturnBadArgument;
    const bool isAsync = (args->asyncWakePort != MACH_PORT_NULL);
    uint32_t outSize = args->structureOutputSize;
    if (args->structureOutputDescriptor)
        outSize = static_cast<uint32_t>(args->structureOutputDescriptor->getLength());

    IOLockLock(_lock);
    if (!_provider || !_provider->accelerator()) {
        IOLockUnlock(_lock);
        return kIOReturnNotReady;
    }

    if (selector == 8 && isAsync) {
        uint64_t cb[2] {};
        readStructIn(args, cb, sizeof(cb));
        uint64_t fnAddr = cb[0];
        uint64_t refcon = cb[1];
        if (!fnAddr && args->asyncReferenceCount > kIOAsyncCalloutFuncIndex) {
            fnAddr = args->asyncReference[kIOAsyncCalloutFuncIndex];
            if (args->asyncReferenceCount > kIOAsyncCalloutRefconIndex)
                refcon = args->asyncReference[kIOAsyncCalloutRefconIndex];
        }
        setAsyncReference64(_asyncRef, args->asyncWakePort, static_cast<mach_vm_address_t>(fnAddr), refcon, _task);
        _hasAsyncRef = (fnAddr != 0);
        uint32_t zero = 0;
        writeStructOut(args, &zero, sizeof(zero));
        IOLockUnlock(_lock);
        return kIOReturnSuccess;
    }

    if (selector == 0 && outSize >= 4U) {
        uint32_t inHdr[8] {};
        readStructIn(args, inHdr, sizeof(inHdr));
        const uint32_t inW = inHdr[0];
        const uint32_t inH = inHdr[1];
        const uint8_t inDepth = (inHdr[4] == 2U) ? 10U : 8U;
        // NVDEC AV1 requires > 64px in both dimensions for lossy DBLK/CDEF streams;
        // reject sub-66px sessions cleanly so VideoToolbox falls back to software decode.
        if ((inW > 0U && inW < 66U) ||
            (inH > 0U && inH < 66U) ||
            inW > kNVAV1MaxDimension ||
            inH > kNVAV1MaxDimension) {
            IOLockUnlock(_lock);
            return kIOReturnUnsupported;
        }
        closeAv1Session();
        _hintW = static_cast<uint16_t>(inW);
        _hintH = static_cast<uint16_t>(inH);
        _hintDepth = inDepth;

        uint32_t outBuf[64] {};
        const uint32_t words = (outSize / 4U) < 64U ? (outSize / 4U) : 64U;
        outBuf[0] = 1U;
        outBuf[16] = 400U;
        const uint64_t sva = ensureSel0Scratch(393216U);
        if (sva) {
            // Disjoint shared regions matching AppleVideoDecoder sel=0 ABI:
            //  +0x08 (outBuf[2..3]):   0 (optional Apple metadata pointer, null-checked)
            //  +0x10 (outBuf[4..5]):   sva + 0x00000 (128 KB: 16 x 0xe58 = 58,752 B frame ring buffer)
            //  +0x18 (outBuf[6..7]):   sva + 0x20000 (64 KB: 0x1858)
            //  +0x20 (outBuf[8..9]):   sva + 0x30000 (64 KB)
            //  +0x28 (outBuf[10..11]): sva + 0x40000 (64 KB: 0x1890 per-frame state; must not alias ring)
            //  +0x30 (outBuf[12..13]): 0 (uint32 flag 0x1524, not a pointer)
            //  +0x38 (outBuf[14..15]): sva + 0x50000 (64 KB: 0xf40)
            static constexpr uint32_t kSel0Offs[5] {0x00000U, 0x20000U, 0x30000U, 0x40000U, 0x50000U};
            static constexpr uint32_t kSel0Words[5] {4U, 6U, 8U, 10U, 14U};
            for (unsigned k = 0; k < 5U; ++k) {
                const uint64_t addr = sva + kSel0Offs[k];
                outBuf[kSel0Words[k]] = static_cast<uint32_t>(addr);
                outBuf[kSel0Words[k] + 1U] = static_cast<uint32_t>(addr >> 32);
            }
        }
        zeroStructOut(args, outSize);
        writeStructOut(args, outBuf, words * 4U);
        if (args->structureOutput)
            args->structureOutputSize = outSize;
        IOLockUnlock(_lock);
        return kIOReturnSuccess;
    }

    if (selector == 1) {
        closeAv1Session();
        zeroStructOut(args, outSize);
        IOLockUnlock(_lock);
        return kIOReturnSuccess;
    }

    if (selector == 3) {
        uint32_t inW32[12] {};
        readStructIn(args, inW32, sizeof(inW32));
        const uint32_t surfaceID = inW32[0];
        const uint32_t size = inW32[2] ? inW32[2] : inW32[8];
        const uint32_t devHandle = inW32[4];
        const uint32_t memType = inW32[5];
        const uint32_t mapFlags = inW32[10];
        uint64_t cpuVA = static_cast<uint64_t>(inW32[6]) | (static_cast<uint64_t>(inW32[7]) << 32);
        const uint32_t memId = _nextMemId++;

        IOBufferMemoryDescriptor *kernBuf = nullptr;
        IOMemoryMap *userMap = nullptr;
        if (!cpuVA && !surfaceID && size > 0U && size <= (64U << 20) && _task) {
            kernBuf = IOBufferMemoryDescriptor::inTaskWithOptions(
                kernel_task, kIODirectionInOut | kIOMemoryKernelUserShared, size, 4096);
            if (kernBuf) {
                if (void *kp = kernBuf->getBytesNoCopy())
                    memset(kp, 0, size);
                userMap = kernBuf->createMappingInTask(_task, 0, kIOMapAnywhere);
                if (userMap)
                    cpuVA = userMap->getAddress();
                else
                    OSSafeReleaseNULL(kernBuf);
            }
        }

        uint32_t slot = (memId - 1U) % kMaxMappings;
        for (uint32_t i = 0; i < kMaxMappings; ++i) {
            if (!_mappings[i].active) {
                slot = i;
                break;
            }
        }
        releaseMapping(_mappings[slot]);
        const uint64_t iova = 0x10000000ULL + (static_cast<uint64_t>(slot) + 1ULL) * 0x01000000ULL;
        _mappings[slot] = AvdMemMapping {
            memId, devHandle, surfaceID, memType, mapFlags, size, cpuVA, iova, kernBuf, userMap, true};

        // Per-frame output IOSurfaces are mapped right before sel=2 with memType==3 and (mapFlags & 0x100)==0.
        if (memType == 3U && surfaceID != 0U && surfaceID != 0xFFFFFFFFU && (mapFlags & 0x100U) == 0U)
            _pendingOutputSurfID = surfaceID;

        uint32_t outBuf[64] {};
        const uint32_t words = (outSize / 4U) < 64U ? (outSize / 4U) : 64U;
        outBuf[0] = static_cast<uint32_t>(cpuVA);
        outBuf[1] = static_cast<uint32_t>(cpuVA >> 32);
        outBuf[2] = static_cast<uint32_t>(iova);
        outBuf[3] = static_cast<uint32_t>(iova >> 32);
        outBuf[4] = size;
        outBuf[5] = 0U;
        outBuf[6] = memId;
        zeroStructOut(args, outSize);
        writeStructOut(args, outBuf, words * 4U);
        if (args->structureOutput)
            args->structureOutputSize = outSize;
        IOLockUnlock(_lock);
        return kIOReturnSuccess;
    }

    if (selector == 4) {
        uint32_t unmapW[8] {};
        readStructIn(args, unmapW, sizeof(unmapW));
        const uint64_t unmapVA = static_cast<uint64_t>(unmapW[0]) | (static_cast<uint64_t>(unmapW[1]) << 32);
        const uint64_t unmapIova = static_cast<uint64_t>(unmapW[2]) | (static_cast<uint64_t>(unmapW[3]) << 32);
        const uint32_t unmapId = unmapW[6];
        for (uint32_t i = 0; i < kMaxMappings; ++i) {
            auto &m = _mappings[i];
            if (!m.active)
                continue;
            const bool match = unmapId ? (m.id == unmapId)
                                       : (unmapVA ? (m.userVA == unmapVA) : (unmapIova && m.iova == unmapIova));
            if (match) {
                releaseMapping(m);
                break;
            }
        }
        zeroStructOut(args, outSize);
        IOLockUnlock(_lock);
        return kIOReturnSuccess;
    }

    if (selector == 2 && _task) {
        memset(_cmdIn, 0, sizeof(_cmdIn));
        const uint32_t copyLen = readStructIn(args, _cmdIn, sizeof(_cmdIn));
        uint64_t bitstreamVA = 0;
        uint32_t primarySurfID = 0, frameId = 0, cmdStatus = 0, decSurfID = 0, dispSurfID = 0, bitstreamLen = 0;
        if (copyLen >= 0x164U) {
            memcpy(&bitstreamVA, _cmdIn + 0x010, sizeof(bitstreamVA));
            memcpy(&primarySurfID, _cmdIn + 0x128, sizeof(primarySurfID));
            memcpy(&frameId, _cmdIn + 0x12c, sizeof(frameId));
            memcpy(&cmdStatus, _cmdIn + 0x130, sizeof(cmdStatus));
            memcpy(&decSurfID, _cmdIn + 0x150, sizeof(decSurfID));
            memcpy(&dispSurfID, _cmdIn + 0x154, sizeof(dispSurfID));
            memcpy(&bitstreamLen, _cmdIn + 0x160, sizeof(bitstreamLen));
        }

        const uint32_t fallbackSurfID = _pendingOutputSurfID;
        _pendingOutputSurfID = 0;

        const auto validSurfId = [](uint32_t id) -> uint32_t {
            return (id != 0U && id != 0xFFFFFFFFU) ? id : 0U;
        };

        bool decodeOk = false;
        if (cmdStatus == 0x33U) {
            // show_existing_frame: AppleVideoDecoder already emitted from ref_frame_map[] and released scratch buffers.
            decodeOk = true;
            if (_av1Session && !_av1Session->isStale() && bitstreamVA && bitstreamLen)
                _av1Session->commitShowExisting(_task, bitstreamVA, bitstreamLen);
        } else {
            uint32_t outSurfID = validSurfId(primarySurfID);
            if (!outSurfID)
                outSurfID = validSurfId(dispSurfID);
            if (!outSurfID)
                outSurfID = validSurfId(decSurfID);
            if (!outSurfID)
                outSurfID = validSurfId(fallbackSurfID);

            IOSurfaceRoot *surfRoot = _provider->surfaceRoot();
            bool releaseRoot = false;
            if (!surfRoot) {
                surfRoot = copyIOSurfaceRoot();
                releaseRoot = (surfRoot != nullptr);
            }
            if (surfRoot && outSurfID && bitstreamVA && bitstreamLen) {
                IOSurface *dstSurf = surfRoot->lookupSurface(outSurfID, _task);
                if (dstSurf) {
                    if (_av1Session && _av1Session->isStale())
                        closeAv1Session();
                    if (!_av1Session) {
                        auto *sess = new NVAv1AvdSession();
                        if (sess && sess->open(_provider->accelerator()))
                            _av1Session = sess;
                        else if (sess)
                            sess->closeSession();
                    }
                    if (_av1Session) {
                        decodeOk = _av1Session->decodeObuFrame(
                            _task, bitstreamVA, bitstreamLen, dstSurf, _hintW, _hintH, _hintDepth);
                    }
                    dstSurf->release();
                }
            }
            if (releaseRoot)
                surfRoot->release();
        }

        zeroStructOut(args, outSize);
        if (_hasAsyncRef) {
            // AppleVideoDecoder AVDFrameReceiver::FrameEvent requires 6 args:
            //   args[0]=0 (OK), args[1]=frameId, args[2]=decodeErr (0=OK), args[3]=frameId&0xf, args[4..5]=0
            io_user_reference_t asyncArgs[6] {0U, frameId, decodeOk ? 0U : 1U, frameId & 0xFU, 0U, 0U};
            sendAsyncResult64(_asyncRef, kIOReturnSuccess, asyncArgs, 6U);
        }
        IOLockUnlock(_lock);
        return kIOReturnSuccess;
    }

    IOLockUnlock(_lock);
    return kIOReturnUnsupported;
}

IOService *nvAppleAvdPublish(IOService *provider, uint32_t arch, uint32_t decodeClass) {
    if (!provider || !nvVideoDecodeSupported(arch, decodeClass, kNVVideoCodecAV1))
        return nullptr;
    auto *avd = new AppleAVD();
    if (!avd)
        return nullptr;
    if (!avd->init() || !avd->attach(provider) || !avd->start(provider)) {
        avd->detach(provider);
        avd->release();
        return nullptr;
    }
    return avd;
}

void nvAppleAvdTeardown(IOService *&service) {
    if (!service)
        return;
    service->terminate();
    OSSafeReleaseNULL(service);
}
