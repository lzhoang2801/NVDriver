//
// NVDisplayAndMemory.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IORangeAllocator.h>
#include <nvidia/hwref/turing/tu102/dev_mmu.h>
#ifdef DEBUG
#include <pexpert/pexpert.h>
#endif

#include "../../../NVGpuCapabilities.h"
#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVCommandQueue.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "ioaccel_abi/ioaccel_video.hpp"

static constexpr size_t kAccelMemMapFlagsOff = 0x10;
static constexpr size_t kAccelMemMapFlagsHiOff = 0x11;
static constexpr size_t kAccelMemMapMemoryOff = 0x18;
static constexpr size_t kAccelMemMapEventOff = 0x38;
static constexpr size_t kAccelMemMapAlignOff = 0x80;
static constexpr size_t kAccelMemMapTaskOff = 0x90;
static constexpr size_t kAccelResFlags0Off = 0x0E;
static constexpr size_t kAccelResFlags1Off = 0x0F;
static constexpr size_t kAccelResTypeOff = 0x14;
static constexpr size_t kAccelResSharedEvPtrOff = 0x20;
static constexpr size_t kAccelResPrepCountOff = 0x28;
static constexpr size_t kAccelResSharedRwOff = 0x30;
static constexpr size_t kAccelResSharedRoOff = 0x38;
static constexpr size_t kAccelResPrimaryMapOff = 0x40;
static constexpr size_t kAccelResSysMemoryOff = 0x80;
static constexpr size_t kAccelResMemoryOff = 0x88;
static constexpr size_t kAccelResAltRoOff = 0x90;
static constexpr size_t kAccelResNumFacesOff = 0xAC;
static constexpr size_t kAccelResFbWidthOff = 0xB0;
static constexpr size_t kAccelResFbHeightOff = 0xB2;
static constexpr size_t kAccelResFbRowBytesOff = 0xB8;
static constexpr size_t kAccelResFbTotalBytesOff = 0xC8;
static constexpr size_t kAccelResFbBytesPerPixelOff = 0xD8;
static constexpr size_t kAccelPipeFbFormatOff = 0x28C;
// The queued barrier excludes later writes to the same surface.
static constexpr size_t kAccelTxnWaitEventOff = 0x60;
static constexpr size_t kAccelResSurfaceStoreOff = 0xE0;
static constexpr size_t kAccelResAliasParentOff = 0xE8;
static constexpr size_t kAccelResSubResParentOff = 0xF8;
static constexpr size_t kAccelResDirtyStartOff = 0x138;
static constexpr size_t kAccelResDirtyEndOff = 0x140;
static constexpr size_t kAccelSharedTaskOff = 0x80;
static constexpr size_t kAccelSysMemDescOff = 0xD0;
static constexpr size_t kAccelSysMemOptionsOff = 0xD8;
static constexpr size_t kAccelSysMemDmaOff = 0x148;
static constexpr size_t kAccelVidMemOwnerResOff = 0x38;
static constexpr size_t kAccelDevCacheSurfaceOff = 0x10;
static constexpr size_t kAccelNewResVendorOff = 0x68;
static constexpr size_t kAccelNewResLinShadowOff = 0x78;
static constexpr uint64_t kBigPageSizeBytes = 64ULL << 10;
static constexpr uint64_t kHugePageSizeBytes = 2ULL << 20;
static constexpr uint64_t kHugePageMask = kHugePageSizeBytes - 1ULL;

static inline uint8_t &accelResFlags0(IOAccelResource2 *res) { return accelField<uint8_t>(res, kAccelResFlags0Off); }
static inline uint8_t accelResFlags0(const IOAccelResource2 *res) {
    return accelField<uint8_t>(res, kAccelResFlags0Off);
}
static inline uint8_t &accelResFlags1(IOAccelResource2 *res) { return accelField<uint8_t>(res, kAccelResFlags1Off); }
static inline uint8_t accelResFlags1(const IOAccelResource2 *res) {
    return accelField<uint8_t>(res, kAccelResFlags1Off);
}
static inline uint8_t accelResType(const IOAccelResource2 *res) { return accelField<uint8_t>(res, kAccelResTypeOff); }
static inline IOAccelEvent *accelResSharedEvent(const IOAccelResource2 *res) {
    return accelField<IOAccelEvent *>(res, kAccelResSharedEvPtrOff);
}
static inline uint32_t accelResPrepCount(const IOAccelResource2 *res) {
    return accelField<uint32_t>(res, kAccelResPrepCountOff);
}
static inline uint8_t *accelResSharedRw(const IOAccelResource2 *res) {
    return accelField<uint8_t *>(res, kAccelResSharedRwOff);
}
static inline uint8_t *accelResSharedRo(const IOAccelResource2 *res) {
    return accelField<uint8_t *>(res, kAccelResSharedRoOff);
}
static inline IOAccelMemoryMap *accelResPrimaryMap(const IOAccelResource2 *res) {
    return accelField<IOAccelMemoryMap *>(res, kAccelResPrimaryMapOff);
}
static inline IOAccelSysMemory *accelResSysMemory(const IOAccelResource2 *res) {
    return accelField<IOAccelSysMemory *>(res, kAccelResSysMemoryOff);
}
static inline IOAccelMemory *&accelResMemory(IOAccelResource2 *res) {
    return accelField<IOAccelMemory *>(res, kAccelResMemoryOff);
}
static inline IOAccelMemory *accelResMemory(const IOAccelResource2 *res) {
    return accelField<IOAccelMemory *>(res, kAccelResMemoryOff);
}
static inline uint8_t *accelResAltRo(const IOAccelResource2 *res) {
    return accelField<uint8_t *>(res, kAccelResAltRoOff);
}
static inline uint8_t accelResNumFaces(const IOAccelResource2 *res) {
    return accelField<uint8_t>(res, kAccelResNumFacesOff);
}
static inline IOAccelResource2 *accelResSurfaceStore(const IOAccelResource2 *res) {
    return accelField<IOAccelResource2 *>(res, kAccelResSurfaceStoreOff);
}
static inline IOAccelResource2 *accelResAliasParent(const IOAccelResource2 *res) {
    return accelField<IOAccelResource2 *>(res, kAccelResAliasParentOff);
}
static inline IOAccelResource2 *accelResSubResParent(const IOAccelResource2 *res) {
    return accelField<IOAccelResource2 *>(res, kAccelResSubResParentOff);
}
static inline uint64_t &accelResDirtyStart(IOAccelResource2 *res) {
    return accelField<uint64_t>(res, kAccelResDirtyStartOff);
}
static inline uint64_t &accelResDirtyEnd(IOAccelResource2 *res) {
    return accelField<uint64_t>(res, kAccelResDirtyEndOff);
}
static inline task_t accelSharedTask(const IOAccelShared2 *shared) {
    return accelField<task_t>(shared, kAccelSharedTaskOff);
}
static inline IOMemoryDescriptor *accelSysMemDescriptor(const IOAccelSysMemory *sysMem) {
    return accelField<IOMemoryDescriptor *>(sysMem, kAccelSysMemDescOff);
}
static inline uint32_t accelSysMemOptions(const IOAccelSysMemory *sysMem) {
    return accelField<uint32_t>(sysMem, kAccelSysMemOptionsOff);
}
static inline IOAccelResource2 *&accelVidMemOwnerRes(IOAccelVidMemory *vidMem) {
    return accelField<IOAccelResource2 *>(vidMem, kAccelVidMemOwnerResOff);
}
static inline const uint32_t *accelNewResVendor(const IOAccelNewResourceArgs *args) {
    return &accelField<uint32_t>(args, kAccelNewResVendorOff);
}
static inline const NVTexLinearShadowInfo *accelNewResLinShadow(const IOAccelNewResourceArgs *args) {
    return &accelField<NVTexLinearShadowInfo>(args, kAccelNewResLinShadowOff);
}
static inline uint32_t &accelMemMapFlags(IOAccelMemoryMap *map) {
    return accelField<uint32_t>(map, kAccelMemMapFlagsOff);
}
static inline uint8_t accelMemMapFlagsByte(const IOAccelMemoryMap *map) {
    return accelField<uint8_t>(map, kAccelMemMapFlagsOff);
}
static inline uint8_t accelMemMapFlagsHi(const IOAccelMemoryMap *map) {
    return accelField<uint8_t>(map, kAccelMemMapFlagsHiOff);
}
static inline IOAccelEvent *accelMemMapEvent(IOAccelMemoryMap *map) {
    return &accelField<IOAccelEvent>(map, kAccelMemMapEventOff);
}
static inline uint64_t &accelMemMapAlign(IOAccelMemoryMap *map) {
    return accelField<uint64_t>(map, kAccelMemMapAlignOff);
}
static inline const IOAccelMemory *accelMemMapMemory(const IOAccelMemoryMap *map) {
    return accelField<const IOAccelMemory *>(map, kAccelMemMapMemoryOff);
}
static inline IOAccelTask *accelMemMapTask(const IOAccelMemoryMap *map) {
    return accelField<IOAccelTask *>(map, kAccelMemMapTaskOff);
}
static inline const IOSurface *accelDevCacheSurface(const IOAccelResource2 *res) {
    const uint8_t *devCache = accelField<const uint8_t *>(res, kAccelResSurfaceStoreOff);
    return devCache ? accelField<const IOSurface *>(devCache, kAccelDevCacheSurfaceOff) : nullptr;
}

static uint64_t alignVramAllocSizeKernel(uint64_t bytes) {
    static constexpr uint64_t kHugeForceThresh = 16ULL << 20;
    if (bytes >= kHugePageSizeBytes) {
        const uint64_t hugeAligned = (bytes + kHugePageSizeBytes - 1ULL) & ~(kHugePageSizeBytes - 1ULL);
        if (bytes >= kHugeForceThresh || (hugeAligned - bytes) * 8ULL <= bytes) {
            return hugeAligned;
        }
        return (bytes + kBigPageSizeBytes - 1ULL) & ~(kBigPageSizeBytes - 1ULL);
    }
    if (bytes >= kBigPageSizeBytes) {
        return (bytes + kBigPageSizeBytes - 1ULL) & ~(kBigPageSizeBytes - 1ULL);
    }
    return (bytes + 4095ULL) & ~4095ULL;
}

static uint32_t fourccColorBpp(uint32_t fourcc) {
    switch (fourcc) {
    case 0x42475241U: // 'BGRA'
    case 0x42475258U: // 'BGRX'
    case 0x52474241U: // 'RGBA'
    case 0x52474258U: // 'RGBX'
    case 0x5231306BU: // 'R10k'
    case 0x6C313072U: // 'l10r'
    case 0x77333072U: // 'w30r'
    case 0x32433136U: // '2C16'
        return 4U;
    case 0x52476841U: // 'RGhA'
    case 0x77343061U: // 'w40a'
        return 8U;
    case 0x52476641U: // 'RGfA'
        return 16U;
    case 0x4C303038U: // 'L008'
        return 1U;
    case 0x32433038U: // '2C08'
    case 0x4C303136U: // 'L016'
        return 2U;
    default:
        return 0U;
    }
}

extern "C" uint32_t surfaceUnlockSeed(const IOSurface *) asm("__ZNK9IOSurface13getUnlockSeedEv");
extern "C" uint32_t surfacePlaneElementWidth(const IOSurface *,
                                             unsigned) asm("__ZNK9IOSurface20getPlaneElementWidthEj");
extern "C" uint32_t surfacePlaneElementHeight(const IOSurface *,
                                              unsigned) asm("__ZNK9IOSurface21getPlaneElementHeightEj");

bool nvClassifyMultiPlaneIOSurfaceForVram(const IOSurface *surface, NVMultiPlaneIOSurfaceInfo &info) {
    if (!surface || surface->getPlaneCount() != info.planeCount || surface->isSysMemOnly())
        return false;
    const auto format = surface->getPixelFormat();
    const bool wide = format == 'x420' || format == 'xf20';
    if (!wide && format != '420v' && format != '420f')
        return false;

    const uint64_t allocation = surface->getAllocSize();
    const uint64_t base = surface->getClientAlignedOffset();
    if (base > UINT32_MAX || (base & 31U) || allocation > UINT64_MAX - kHugePageMask)
        return false;
    const uint64_t aligned = alignVramAllocSizeKernel(allocation);
    info.base = static_cast<uint32_t>(base);
    for (unsigned i = 0; i < info.planeCount; ++i) {
        const uint32_t bpp = (wide ? 2U : 1U) << i;
        const uint64_t width = surface->getPlaneWidth(i), height = surface->getPlaneHeight(i);
        const uint64_t pitch = surface->getPlaneBytesPerRow(i), offset = surface->getPlaneOffset(i);
        const uint32_t minimum = i ? 1U : 2U;
        if (surfacePlaneElementWidth(surface, i) != 1 ||
            surfacePlaneElementHeight(surface, i) != 1 ||
            surface->getPlaneBytesPerElement(i) != bpp ||
            width < minimum ||
            height < minimum ||
            width > 16384 ||
            height > 16384 ||
            pitch < width * bpp ||
            pitch > 0x10000000ULL ||
            ((pitch | offset) & 31U) ||
            offset > UINT32_MAX - base ||
            offset > allocation)
            return false;
        // The bounded dimensions and pitch fit in 42 bits. Extended pixels precede the visible origin.
        const uint64_t span = (height - 1) * pitch + width * bpp;
        if (span > allocation - offset || base > aligned - offset - span)
            return false;
        info.planes[i] = NVMultiPlaneIOSurfaceInfo::Plane {static_cast<uint32_t>(width),
                                                           static_cast<uint32_t>(height),
                                                           static_cast<uint32_t>(pitch),
                                                           bpp,
                                                           offset,
                                                           span};
    }
    const auto &y = info.planes[0], &uv = info.planes[1];
    return y.offset + y.visibleBytes <= uv.offset || uv.offset + uv.visibleBytes <= y.offset;
}

bool nvClassifyIOSurfaceForVram(const IOSurface *surface,
                                uint32_t *outBpp,
                                uint32_t *outWidth,
                                uint32_t *outHeight,
                                uint32_t *outLinearPitch,
                                uint64_t *outLinearOffset) {
    if (surface == nullptr || surface->isSysMemOnly()) {
        return false;
    }
    // Single-plane IOSurfaces report planeCount 0 or 1. Multi-planar YUV reports >= 2.
    if (surface->getPlaneCount() > 1U) {
        return false;
    }
    if (surface->getElementWidth() > 1U || surface->getElementHeight() > 1U) {
        return false;
    }
    const uint32_t bpp = fourccColorBpp(surface->getPixelFormat());
    if (bpp == 0 || surface->getBytesPerElement() != bpp) {
        return false;
    }
    const uint64_t width64 = static_cast<uint64_t>(surface->getWidth());
    const uint64_t height64 = static_cast<uint64_t>(surface->getHeight());
    // Require 2D extent (height >= 2) so 1D buffer-backed IOSurfaces stay linear sysmem.
    if (width64 < 1ULL || height64 < 2ULL || width64 > 16384ULL || height64 > 16384ULL) {
        return false;
    }
    const uint64_t pitch64 = static_cast<uint64_t>(surface->getPlaneBytesPerRow(0U));
    const uint64_t offset64 = static_cast<uint64_t>(surface->getPlaneOffset(0U));
    const uint64_t alloc64 = static_cast<uint64_t>(surface->getAllocSize());
    if (pitch64 < width64 * bpp || pitch64 > 0x10000000ULL) {
        return false;
    }
    if (offset64 > alloc64 || pitch64 * height64 > (alloc64 - offset64)) {
        return false;
    }
    if (outBpp != nullptr)
        *outBpp = bpp;
    if (outWidth != nullptr)
        *outWidth = static_cast<uint32_t>(width64);
    if (outHeight != nullptr)
        *outHeight = static_cast<uint32_t>(height64);
    if (outLinearPitch != nullptr)
        *outLinearPitch = static_cast<uint32_t>(pitch64);
    if (outLinearOffset != nullptr)
        *outLinearOffset = offset64;
    return true;
}

static void computeBlockLinear2DLayout(bool isBlackwellB,
                                       uint32_t width,
                                       uint32_t height,
                                       uint32_t bpp,
                                       uint8_t *outYLog2,
                                       uint8_t *outBwGobKind,
                                       uint32_t *outTiledRowStride,
                                       uint64_t *outRawBytes,
                                       uint64_t *outAlignedVramBytes) {
    uint8_t yLog2 = 0;
    if (height >= 86U)
        yLog2 = 4;
    else if (height >= 43U)
        yLog2 = 3;
    else if (height >= 22U)
        yLog2 = 2;
    else if (height >= 11U)
        yLog2 = 1;

    uint8_t bwGobKind = 0;
    if (isBlackwellB) {
        if (bpp == 1U)
            bwGobKind = 1U;
        else if (bpp == 2U)
            bwGobKind = 2U;
    }

    const uint32_t tiledRowStride = (width * bpp + 63U) & ~63U;
    const uint32_t tileHeightPx = 8U << yLog2;
    const uint32_t alignedHeight = (height + tileHeightPx - 1U) & ~(tileHeightPx - 1U);
    const uint64_t rawBytes = static_cast<uint64_t>(tiledRowStride) * static_cast<uint64_t>(alignedHeight);

    *outYLog2 = yLog2;
    *outBwGobKind = bwGobKind;
    *outTiledRowStride = tiledRowStride;
    *outRawBytes = rawBytes;
    *outAlignedVramBytes = alignVramAllocSizeKernel(rawBytes);
}

static bool nvCollectPages(IOAccelMemory *mem, IODMACommand *dma, uint64_t offset, uint64_t *pages, uint32_t count) {
    constexpr UInt32 capacity = 16;
    IODMACommand::Segment64 segments[capacity];
    while (count) {
        UInt32 n = 1;
        if (dma) {
            UInt64 next = offset;
            const UInt32 limit = count < capacity ? count : capacity;
            n = limit;
            if (dma->gen64IOVMSegments(&next, segments, &n) != kIOReturnSuccess || !n || n > limit || next <= offset) {
                return false;
            }
        } else {
            segments[0].fLength = 0;
            segments[0].fIOVMAddr = mem->getPhysicalSegment(offset, &segments[0].fLength);
        }
        for (UInt32 i = 0; i < n && count; ++i) {
            const auto &seg = segments[i];
            if (!seg.fIOVMAddr || seg.fLength < 4096) {
                return false;
            }
            const uint64_t available = seg.fLength >> 12;
            const uint32_t take = available < count ? static_cast<uint32_t>(available) : count;
            const uint64_t base = seg.fIOVMAddr & ~4095ULL;
            for (uint32_t j = 0; j < take; ++j) {
                *pages++ = base + (static_cast<uint64_t>(j) << 12);
            }
            offset += static_cast<uint64_t>(take) << 12;
            count -= take;
            if (seg.fLength & 4095ULL) {
                // Resume at the next whole page, as the single-segment accessor does.
                break;
            }
        }
    }
    return true;
}

bool NVSysMemory::collectPages(uint64_t offset, uint64_t *pages, uint32_t count) {
    // The backing wire owns the mapped command. Paging and video share its segment cursor.
    NVScopedLock guard(_dmaLock);
    return nvCollectPages(this, accelField<IODMACommand *>(this, kAccelSysMemDmaOff), offset, pages, count);
}

bool nvExtractPageRangeFromAccelMemory(const IOAccelMemory *memObj,
                                       uint64_t startByteOff,
                                       uint64_t byteLen,
                                       uint64_t **outPages,
                                       uint32_t *outPageCount,
                                       uint64_t *outBaseByteOff) {
    if (memObj == nullptr ||
        byteLen == 0 ||
        outPages == nullptr ||
        outPageCount == nullptr ||
        outBaseByteOff == nullptr) {
        return false;
    }
    *outPages = nullptr;
    *outPageCount = 0;
    *outBaseByteOff = 0;

    if (startByteOff > UINT64_MAX - byteLen || startByteOff + byteLen > UINT64_MAX - 4095ULL) {
        return false;
    }
    const uint64_t baseOff = startByteOff & ~4095ULL;
    const uint64_t endOff = (startByteOff + byteLen + 4095ULL) & ~4095ULL;
    if (endOff <= baseOff) {
        return false;
    }
    const uint64_t pageCount64 = (endOff - baseOff) >> 12;
    if (pageCount64 == 0 || pageCount64 > kNVMaxImportPages) {
        return false;
    }
    const uint32_t pageCount = static_cast<uint32_t>(pageCount64);

    auto *pages = static_cast<uint64_t *>(IOMalloc(sizeof(uint64_t) * pageCount));
    if (!pages) {
        return false;
    }

    auto *memory = const_cast<IOAccelMemory *>(memObj);
    auto *sys = OSDynamicCast(NVSysMemory, memory);
    if (!(sys ? sys->collectPages(baseOff, pages, pageCount)
              : nvCollectPages(memory, nullptr, baseOff, pages, pageCount))) {
        IOFree(pages, sizeof(uint64_t) * pageCount);
        return false;
    }

    *outPages = pages;
    *outPageCount = pageCount;
    *outBaseByteOff = baseOff;
    return true;
}

bool nvExtractPagesFromAccelMemory(const IOAccelMemory *memObj,
                                   uint64_t totalBytes,
                                   uint64_t **outPages,
                                   uint32_t *outPageCount) {
    uint64_t baseOff = 0;
    return nvExtractPageRangeFromAccelMemory(memObj, 0ULL, totalBytes, outPages, outPageCount, &baseOff);
}

IOMemoryDescriptor *nvGetSysMemoryDescriptor(const IOAccelMemory *memObj) {
    if (!memObj) {
        return nullptr;
    }
    const auto *sysMem = OSDynamicCast(IOAccelSysMemory, const_cast<IOAccelMemory *>(memObj));
    if (!sysMem) {
        return nullptr;
    }
    // IOAccelSysMemory stores its backing IOMemoryDescriptor* at offset +0xD0 across all constructors.
    return accelSysMemDescriptor(sysMem);
}

uint32_t nvSysMemoryImportFlags(const IOAccelMemory *memObj) {
    uint32_t sysImportFlags = NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED | NVRM_MEM_FLAG_GPU_CACHED;
    const auto *sysMem = OSDynamicCast(IOAccelSysMemory, const_cast<IOAccelMemory *>(memObj));
    if (sysMem) {
        const uint32_t sysOpts = accelSysMemOptions(sysMem);
        const uint32_t cacheBits = sysOpts & kIOMapCacheMask;
        if (cacheBits == kIOMapWriteCombineCache) {
            sysImportFlags = NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_WRITE_COMB;
        } else if (cacheBits == kIOMapInhibitCache) {
            sysImportFlags = NVRM_MEM_FLAG_SYSMEM;
        }
    }
    return sysImportFlags;
}

OSDefineMetaClassAndStructors(NVDisplayMachine, super);

bool NVDisplayMachine::displayModeWillChange() { return true; }
bool NVDisplayMachine::displayModeDidChange() { return true; }

static int32_t f32BitsToInt32(uint32_t bits) {
    const uint32_t sign = (bits >> 31) & 1U;
    const uint32_t exp = (bits >> 23) & 0xFFU;
    const uint32_t frac = bits & 0x7FFFFFU;
    if (exp == 0xFFU) {
        if (frac != 0U) {
            return 0;
        }
        return (sign != 0U) ? INT32_MIN : INT32_MAX;
    }
    const int32_t e = static_cast<int32_t>(exp) - 127;
    if (e < -1) {
        return 0;
    }
    if (e >= 31) {
        return (sign != 0U) ? INT32_MIN : INT32_MAX;
    }
    const uint64_t mant = (1ULL << 23) | static_cast<uint64_t>(frac);
    uint64_t mag = 0ULL;
    if (e >= 23) {
        mag = mant << static_cast<uint32_t>(e - 23);
    } else {
        const uint32_t shift = static_cast<uint32_t>(23 - e);
        mag = (mant + (1ULL << (shift - 1U))) >> shift;
    }
    return (sign != 0U) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

static int32_t f32BitsToS3_16(uint32_t bits) {
    static constexpr int32_t kMinS3_16 = -0x80000;
    static constexpr int32_t kMaxS3_16 = 0x7FFFF;
    const uint32_t sign = (bits >> 31) & 1U;
    const uint32_t exp = (bits >> 23) & 0xFFU;
    const uint32_t frac = bits & 0x7FFFFFU;
    if (exp == 0xFFU) {
        if (frac != 0U) {
            return 0;
        }
        return (sign != 0U) ? kMinS3_16 : kMaxS3_16;
    }
    if (exp == 0U) {
        return 0;
    }
    const int32_t se = static_cast<int32_t>(exp) - 127 + 16;
    if (se < -1) {
        return 0;
    }
    if (se >= 19) {
        return (sign != 0U) ? kMinS3_16 : kMaxS3_16;
    }
    const uint64_t mant = (1ULL << 23) | static_cast<uint64_t>(frac);
    const uint32_t shift = static_cast<uint32_t>(23 - se);
    const uint64_t mag = (mant + (1ULL << (shift - 1U))) >> shift;
    if (sign != 0U) {
        if (mag >= 0x80000ULL) {
            return kMinS3_16;
        }
        return -static_cast<int32_t>(mag);
    }
    if (mag > 0x7FFFFULL) {
        return kMaxS3_16;
    }
    return static_cast<int32_t>(mag);
}

static uint16_t f32BitsToFp16(uint32_t bits) {
    const uint32_t sign = (bits >> 16) & 0x8000U;
    const uint32_t exponent = (bits >> 23) & 255U;
    if (exponent < 102U) {
        return static_cast<uint16_t>(sign);
    }
    if (exponent > 142U) {
        return static_cast<uint16_t>(sign | 0x7bffU);
    }
    const uint32_t mantissa = (bits & 0x7fffffU) | 0x800000U;
    const uint32_t shift = exponent < 113U ? 126U - exponent : 13U;
    // Round to nearest even, including the transition from subnormal to normal.
    const uint32_t half = 1U << (shift - 1U);
    const uint32_t rounded = (mantissa + half - 1U + ((mantissa >> shift) & 1U)) >> shift;
    const uint32_t value = rounded + (exponent > 113U ? (exponent - 113U) << 10 : 0U);
    return static_cast<uint16_t>(sign | (value < 0x7c00U ? value : 0x7bffU));
}

static uint16_t f32BitsToUnorm16(uint32_t bits) {
    const uint32_t sign = (bits >> 31) & 1U;
    const uint32_t exp = (bits >> 23) & 0xFFU;
    const uint32_t frac = bits & 0x7FFFFFU;
    if (sign != 0U) {
        return 0U;
    }
    if (exp == 0xFFU) {
        return (frac != 0U) ? 0U : 65535U;
    }
    if (exp >= 127U) {
        return 65535U;
    }
    if (exp < 110U) {
        return 0U;
    }
    const uint64_t mant = (1ULL << 23) | static_cast<uint64_t>(frac);
    const uint32_t shift = (127U - exp) + 23U;
    const uint64_t scaled = mant * 65535ULL;
    const uint64_t rounded = (scaled + (1ULL << (shift - 1U))) >> shift;
    return (rounded >= 65535ULL) ? 65535U : static_cast<uint16_t>(rounded);
}

bool NVResource::isLinearSwapBuffer() const {
    if (hasLinearShadow()) {
        return false;
    }
    const auto *surface = accelDevCacheSurface(this);
    return surface ? surface->getPlaneCount() <= 1U && surface->getPlaneOffset(0U) == 0U : isFramebuffer();
}

static bool translateIOSurfacePixelFormat(uint32_t fourcc, uint32_t *outFmt) {
    if (outFmt == nullptr) {
        return false;
    }
    switch (fourcc) {
    case 0x42475241U: // 'BGRA'
        *outFmt = NVRM_DISPLAY_FMT_A8R8G8B8;
        return true;
    case 0x42475258U: // 'BGRX'
        *outFmt = NVRM_DISPLAY_FMT_X8R8G8B8;
        return true;
    case 0x52474241U: // 'RGBA'
        *outFmt = NVRM_DISPLAY_FMT_A8B8G8R8;
        return true;
    case 0x52474258U: // 'RGBX'
        *outFmt = NVRM_DISPLAY_FMT_X8B8G8R8;
        return true;
    case 0x6C313072U: // 'l10r'
        *outFmt = NVRM_DISPLAY_FMT_A2R10G10B10;
        return true;
    case 0x77333072U: // 'w30r'
        *outFmt = NVRM_DISPLAY_FMT_X2B10G10R10_XR;
        return true;
    case 0x52476841U: // 'RGhA'
        *outFmt = NVRM_DISPLAY_FMT_RF16GF16BF16AF16;
        return true;
    default:
        return false;
    }
}

// DIRECT10 uses binary16 sRGB EOTF samples at i/1023. The uploader duplicates the last knot.
// clang-format off
static constexpr uint16_t kSrgbToLinear[1024] {
    0x0000, 0x04F5, 0x08F5, 0x0B70, 0x0CF5, 0x0E33, 0x0F70, 0x1057, 0x10F5, 0x1194, 0x1233, 0x12D1,
    0x1370, 0x1407, 0x1457, 0x14A6, 0x14F5, 0x1545, 0x1594, 0x15E3, 0x1633, 0x1682, 0x16D1, 0x1721,
    0x1770, 0x17BF, 0x1807, 0x182F, 0x1857, 0x187E, 0x18A6, 0x18CE, 0x18F5, 0x191D, 0x1945, 0x196C,
    0x1994, 0x19BC, 0x19E3, 0x1A0B, 0x1A33, 0x1A5A, 0x1A83, 0x1AAC, 0x1AD5, 0x1AFF, 0x1B2A, 0x1B55,
    0x1B81, 0x1BAE, 0x1BDB, 0x1C04, 0x1C1B, 0x1C33, 0x1C4B, 0x1C63, 0x1C7B, 0x1C94, 0x1CAD, 0x1CC6,
    0x1CE0, 0x1CFA, 0x1D14, 0x1D2E, 0x1D49, 0x1D64, 0x1D80, 0x1D9C, 0x1DB8, 0x1DD4, 0x1DF1, 0x1E0E,
    0x1E2B, 0x1E49, 0x1E67, 0x1E86, 0x1EA4, 0x1EC3, 0x1EE3, 0x1F02, 0x1F22, 0x1F43, 0x1F63, 0x1F84,
    0x1FA6, 0x1FC7, 0x1FE9, 0x2006, 0x2017, 0x2029, 0x203A, 0x204C, 0x205E, 0x2070, 0x2083, 0x2095,
    0x20A8, 0x20BB, 0x20CE, 0x20E1, 0x20F4, 0x2108, 0x211C, 0x2130, 0x2144, 0x2158, 0x216C, 0x2181,
    0x2196, 0x21AB, 0x21C0, 0x21D5, 0x21EB, 0x2201, 0x2216, 0x222D, 0x2243, 0x2259, 0x2270, 0x2287,
    0x229E, 0x22B5, 0x22CC, 0x22E4, 0x22FB, 0x2313, 0x232B, 0x2343, 0x235C, 0x2375, 0x238D, 0x23A6,
    0x23C0, 0x23D9, 0x23F3, 0x2406, 0x2413, 0x2420, 0x242D, 0x243B, 0x2448, 0x2455, 0x2463, 0x2471,
    0x247E, 0x248C, 0x249A, 0x24A8, 0x24B6, 0x24C4, 0x24D3, 0x24E1, 0x24F0, 0x24FE, 0x250D, 0x251C,
    0x252B, 0x253A, 0x2549, 0x2558, 0x2567, 0x2577, 0x2586, 0x2596, 0x25A6, 0x25B5, 0x25C5, 0x25D5,
    0x25E5, 0x25F6, 0x2606, 0x2616, 0x2627, 0x2637, 0x2648, 0x2659, 0x266A, 0x267B, 0x268C, 0x269D,
    0x26AF, 0x26C0, 0x26D1, 0x26E3, 0x26F5, 0x2707, 0x2719, 0x272B, 0x273D, 0x274F, 0x2761, 0x2774,
    0x2787, 0x2799, 0x27AC, 0x27BF, 0x27D2, 0x27E5, 0x27F8, 0x2806, 0x280F, 0x2819, 0x2823, 0x282D,
    0x2837, 0x2841, 0x284B, 0x2855, 0x285F, 0x2869, 0x2873, 0x287E, 0x2888, 0x2893, 0x289D, 0x28A7,
    0x28B2, 0x28BD, 0x28C7, 0x28D2, 0x28DD, 0x28E8, 0x28F3, 0x28FE, 0x2909, 0x2914, 0x291F, 0x292A,
    0x2935, 0x2940, 0x294C, 0x2957, 0x2963, 0x296E, 0x297A, 0x2985, 0x2991, 0x299D, 0x29A8, 0x29B4,
    0x29C0, 0x29CC, 0x29D8, 0x29E4, 0x29F0, 0x29FD, 0x2A09, 0x2A15, 0x2A21, 0x2A2E, 0x2A3A, 0x2A47,
    0x2A53, 0x2A60, 0x2A6D, 0x2A7A, 0x2A86, 0x2A93, 0x2AA0, 0x2AAD, 0x2ABA, 0x2AC7, 0x2AD4, 0x2AE2,
    0x2AEF, 0x2AFC, 0x2B0A, 0x2B17, 0x2B25, 0x2B32, 0x2B40, 0x2B4D, 0x2B5B, 0x2B69, 0x2B77, 0x2B85,
    0x2B93, 0x2BA1, 0x2BAF, 0x2BBD, 0x2BCB, 0x2BD9, 0x2BE8, 0x2BF6, 0x2C02, 0x2C0A, 0x2C11, 0x2C18,
    0x2C1F, 0x2C27, 0x2C2E, 0x2C36, 0x2C3D, 0x2C45, 0x2C4C, 0x2C54, 0x2C5B, 0x2C63, 0x2C6B, 0x2C72,
    0x2C7A, 0x2C82, 0x2C89, 0x2C91, 0x2C99, 0x2CA1, 0x2CA9, 0x2CB1, 0x2CB9, 0x2CC1, 0x2CC9, 0x2CD1,
    0x2CD9, 0x2CE1, 0x2CE9, 0x2CF1, 0x2CF9, 0x2D02, 0x2D0A, 0x2D12, 0x2D1A, 0x2D23, 0x2D2B, 0x2D34,
    0x2D3C, 0x2D45, 0x2D4D, 0x2D56, 0x2D5E, 0x2D67, 0x2D6F, 0x2D78, 0x2D81, 0x2D89, 0x2D92, 0x2D9B,
    0x2DA4, 0x2DAD, 0x2DB6, 0x2DBE, 0x2DC7, 0x2DD0, 0x2DD9, 0x2DE2, 0x2DEB, 0x2DF5, 0x2DFE, 0x2E07,
    0x2E10, 0x2E19, 0x2E23, 0x2E2C, 0x2E35, 0x2E3F, 0x2E48, 0x2E51, 0x2E5B, 0x2E64, 0x2E6E, 0x2E77,
    0x2E81, 0x2E8B, 0x2E94, 0x2E9E, 0x2EA8, 0x2EB1, 0x2EBB, 0x2EC5, 0x2ECF, 0x2ED9, 0x2EE3, 0x2EEC,
    0x2EF6, 0x2F00, 0x2F0B, 0x2F15, 0x2F1F, 0x2F29, 0x2F33, 0x2F3D, 0x2F47, 0x2F52, 0x2F5C, 0x2F66,
    0x2F71, 0x2F7B, 0x2F86, 0x2F90, 0x2F9A, 0x2FA5, 0x2FB0, 0x2FBA, 0x2FC5, 0x2FCF, 0x2FDA, 0x2FE5,
    0x2FF0, 0x2FFA, 0x3003, 0x3008, 0x300E, 0x3013, 0x3018, 0x301E, 0x3024, 0x3029, 0x302F, 0x3034,
    0x303A, 0x303F, 0x3045, 0x304B, 0x3050, 0x3056, 0x305C, 0x3061, 0x3067, 0x306D, 0x3073, 0x3078,
    0x307E, 0x3084, 0x308A, 0x3090, 0x3095, 0x309B, 0x30A1, 0x30A7, 0x30AD, 0x30B3, 0x30B9, 0x30BF,
    0x30C5, 0x30CB, 0x30D1, 0x30D7, 0x30DD, 0x30E3, 0x30E9, 0x30EF, 0x30F5, 0x30FC, 0x3102, 0x3108,
    0x310E, 0x3114, 0x311B, 0x3121, 0x3127, 0x312D, 0x3134, 0x313A, 0x3140, 0x3147, 0x314D, 0x3153,
    0x315A, 0x3160, 0x3167, 0x316D, 0x3174, 0x317A, 0x3181, 0x3187, 0x318E, 0x3194, 0x319B, 0x31A1,
    0x31A8, 0x31AF, 0x31B5, 0x31BC, 0x31C3, 0x31C9, 0x31D0, 0x31D7, 0x31DE, 0x31E5, 0x31EB, 0x31F2,
    0x31F9, 0x3200, 0x3207, 0x320E, 0x3214, 0x321B, 0x3222, 0x3229, 0x3230, 0x3237, 0x323E, 0x3245,
    0x324C, 0x3253, 0x325B, 0x3262, 0x3269, 0x3270, 0x3277, 0x327E, 0x3285, 0x328D, 0x3294, 0x329B,
    0x32A2, 0x32AA, 0x32B1, 0x32B8, 0x32C0, 0x32C7, 0x32CE, 0x32D6, 0x32DD, 0x32E5, 0x32EC, 0x32F3,
    0x32FB, 0x3302, 0x330A, 0x3312, 0x3319, 0x3321, 0x3328, 0x3330, 0x3338, 0x333F, 0x3347, 0x334F,
    0x3356, 0x335E, 0x3366, 0x336D, 0x3375, 0x337D, 0x3385, 0x338D, 0x3395, 0x339C, 0x33A4, 0x33AC,
    0x33B4, 0x33BC, 0x33C4, 0x33CC, 0x33D4, 0x33DC, 0x33E4, 0x33EC, 0x33F4, 0x33FC, 0x3402, 0x3406,
    0x340A, 0x340E, 0x3413, 0x3417, 0x341B, 0x341F, 0x3423, 0x3427, 0x342B, 0x342F, 0x3434, 0x3438,
    0x343C, 0x3440, 0x3444, 0x3449, 0x344D, 0x3451, 0x3455, 0x345A, 0x345E, 0x3462, 0x3466, 0x346B,
    0x346F, 0x3473, 0x3478, 0x347C, 0x3480, 0x3485, 0x3489, 0x348D, 0x3492, 0x3496, 0x349B, 0x349F,
    0x34A3, 0x34A8, 0x34AC, 0x34B1, 0x34B5, 0x34BA, 0x34BE, 0x34C3, 0x34C7, 0x34CC, 0x34D0, 0x34D5,
    0x34D9, 0x34DE, 0x34E2, 0x34E7, 0x34EB, 0x34F0, 0x34F5, 0x34F9, 0x34FE, 0x3502, 0x3507, 0x350C,
    0x3510, 0x3515, 0x351A, 0x351E, 0x3523, 0x3528, 0x352C, 0x3531, 0x3536, 0x353B, 0x353F, 0x3544,
    0x3549, 0x354E, 0x3553, 0x3557, 0x355C, 0x3561, 0x3566, 0x356B, 0x356F, 0x3574, 0x3579, 0x357E,
    0x3583, 0x3588, 0x358D, 0x3592, 0x3597, 0x359C, 0x35A0, 0x35A5, 0x35AA, 0x35AF, 0x35B4, 0x35B9,
    0x35BE, 0x35C3, 0x35C8, 0x35CD, 0x35D2, 0x35D8, 0x35DD, 0x35E2, 0x35E7, 0x35EC, 0x35F1, 0x35F6,
    0x35FB, 0x3600, 0x3605, 0x360B, 0x3610, 0x3615, 0x361A, 0x361F, 0x3625, 0x362A, 0x362F, 0x3634,
    0x3639, 0x363F, 0x3644, 0x3649, 0x364F, 0x3654, 0x3659, 0x365E, 0x3664, 0x3669, 0x366F, 0x3674,
    0x3679, 0x367F, 0x3684, 0x3689, 0x368F, 0x3694, 0x369A, 0x369F, 0x36A5, 0x36AA, 0x36AF, 0x36B5,
    0x36BA, 0x36C0, 0x36C5, 0x36CB, 0x36D0, 0x36D6, 0x36DC, 0x36E1, 0x36E7, 0x36EC, 0x36F2, 0x36F8,
    0x36FD, 0x3703, 0x3708, 0x370E, 0x3714, 0x3719, 0x371F, 0x3725, 0x372A, 0x3730, 0x3736, 0x373C,
    0x3741, 0x3747, 0x374D, 0x3753, 0x3758, 0x375E, 0x3764, 0x376A, 0x3770, 0x3775, 0x377B, 0x3781,
    0x3787, 0x378D, 0x3793, 0x3799, 0x379E, 0x37A4, 0x37AA, 0x37B0, 0x37B6, 0x37BC, 0x37C2, 0x37C8,
    0x37CE, 0x37D4, 0x37DA, 0x37E0, 0x37E6, 0x37EC, 0x37F2, 0x37F8, 0x37FE, 0x3802, 0x3805, 0x3808,
    0x380B, 0x380E, 0x3812, 0x3815, 0x3818, 0x381B, 0x381E, 0x3821, 0x3824, 0x3827, 0x382A, 0x382D,
    0x3830, 0x3834, 0x3837, 0x383A, 0x383D, 0x3840, 0x3843, 0x3846, 0x384A, 0x384D, 0x3850, 0x3853,
    0x3856, 0x385A, 0x385D, 0x3860, 0x3863, 0x3866, 0x386A, 0x386D, 0x3870, 0x3873, 0x3876, 0x387A,
    0x387D, 0x3880, 0x3883, 0x3887, 0x388A, 0x388D, 0x3891, 0x3894, 0x3897, 0x389A, 0x389E, 0x38A1,
    0x38A4, 0x38A8, 0x38AB, 0x38AE, 0x38B2, 0x38B5, 0x38B8, 0x38BC, 0x38BF, 0x38C2, 0x38C6, 0x38C9,
    0x38CD, 0x38D0, 0x38D3, 0x38D7, 0x38DA, 0x38DD, 0x38E1, 0x38E4, 0x38E8, 0x38EB, 0x38EF, 0x38F2,
    0x38F5, 0x38F9, 0x38FC, 0x3900, 0x3903, 0x3907, 0x390A, 0x390E, 0x3911, 0x3915, 0x3918, 0x391C,
    0x391F, 0x3923, 0x3926, 0x392A, 0x392D, 0x3931, 0x3934, 0x3938, 0x393B, 0x393F, 0x3943, 0x3946,
    0x394A, 0x394D, 0x3951, 0x3954, 0x3958, 0x395C, 0x395F, 0x3963, 0x3967, 0x396A, 0x396E, 0x3971,
    0x3975, 0x3979, 0x397C, 0x3980, 0x3984, 0x3987, 0x398B, 0x398F, 0x3992, 0x3996, 0x399A, 0x399D,
    0x39A1, 0x39A5, 0x39A9, 0x39AC, 0x39B0, 0x39B4, 0x39B8, 0x39BB, 0x39BF, 0x39C3, 0x39C7, 0x39CA,
    0x39CE, 0x39D2, 0x39D6, 0x39D9, 0x39DD, 0x39E1, 0x39E5, 0x39E9, 0x39EC, 0x39F0, 0x39F4, 0x39F8,
    0x39FC, 0x3A00, 0x3A04, 0x3A07, 0x3A0B, 0x3A0F, 0x3A13, 0x3A17, 0x3A1B, 0x3A1F, 0x3A23, 0x3A26,
    0x3A2A, 0x3A2E, 0x3A32, 0x3A36, 0x3A3A, 0x3A3E, 0x3A42, 0x3A46, 0x3A4A, 0x3A4E, 0x3A52, 0x3A56,
    0x3A5A, 0x3A5E, 0x3A62, 0x3A66, 0x3A6A, 0x3A6E, 0x3A72, 0x3A76, 0x3A7A, 0x3A7E, 0x3A82, 0x3A86,
    0x3A8A, 0x3A8E, 0x3A92, 0x3A96, 0x3A9A, 0x3A9E, 0x3AA2, 0x3AA6, 0x3AAA, 0x3AAF, 0x3AB3, 0x3AB7,
    0x3ABB, 0x3ABF, 0x3AC3, 0x3AC7, 0x3ACB, 0x3AD0, 0x3AD4, 0x3AD8, 0x3ADC, 0x3AE0, 0x3AE4, 0x3AE9,
    0x3AED, 0x3AF1, 0x3AF5, 0x3AF9, 0x3AFE, 0x3B02, 0x3B06, 0x3B0A, 0x3B0E, 0x3B13, 0x3B17, 0x3B1B,
    0x3B1F, 0x3B24, 0x3B28, 0x3B2C, 0x3B30, 0x3B35, 0x3B39, 0x3B3D, 0x3B42, 0x3B46, 0x3B4A, 0x3B4F,
    0x3B53, 0x3B57, 0x3B5C, 0x3B60, 0x3B64, 0x3B69, 0x3B6D, 0x3B71, 0x3B76, 0x3B7A, 0x3B7E, 0x3B83,
    0x3B87, 0x3B8C, 0x3B90, 0x3B94, 0x3B99, 0x3B9D, 0x3BA2, 0x3BA6, 0x3BAB, 0x3BAF, 0x3BB3, 0x3BB8,
    0x3BBC, 0x3BC1, 0x3BC5, 0x3BCA, 0x3BCE, 0x3BD3, 0x3BD7, 0x3BDC, 0x3BE0, 0x3BE5, 0x3BE9, 0x3BEE,
    0x3BF2, 0x3BF7, 0x3BFB, 0x3C00,
};
// clang-format on

static bool configureInputTransfer(const IOAccelDisplayPipePreCSCLinearizationVID *vid, NVRMDisplayLutUpdate &lut) {
    if (!vid || vid->getPlane() != 0U || vid->getType() != 1ULL) {
        return false;
    }
    switch (vid->getConfigurationID()) {
    case NVRM_DISPLAY_DEGAMMA_LINEAR:
        lut.enabled = 0U;
        return true;
    case NVRM_DISPLAY_DEGAMMA_SRGB:
        lut.red = kSrgbToLinear;
        lut.entryCount = sizeof(kSrgbToLinear) / sizeof(kSrgbToLinear[0]);
        lut.bitWidth = 16U;
        lut.enabled = 1U;
        lut.isFp16 = 1U;
        return true;
    default:
        return false;
    }
}

static constexpr uint64_t kDirtyPlane0 = 1ULL;
static constexpr uint64_t kDirtyPlane0Gamma = 0x04ULL;
static constexpr uint64_t kDirtyPlane1Gamma = 0x08ULL;
static constexpr uint64_t kDirtyPipePreGamma = 0x20ULL;
static constexpr uint64_t kDirtyPipeCsc = 0x40ULL;
static constexpr uint64_t kDirtyPipePostGamma = 0x80ULL;
static constexpr uint64_t kDirtyTimestamp = 0x100ULL;
static constexpr uint64_t kDirtyPreCscVid = 0x200ULL;
static constexpr uint64_t kDirtyPostCscVid = 0x400ULL;
static constexpr uint64_t kDirtyVerticalBlanking = 0x10000ULL;
static constexpr uint32_t kOptionVSync = 0x01U;
static constexpr uint32_t kOptionHSync = 0x20U;

struct DisplayLutBuffer {
    uint16_t *samples = nullptr;
    size_t bytes = 0;

    ~DisplayLutBuffer() {
        if (samples) {
            IOFree(samples, bytes);
        }
    }
};

static IOReturn prepareGammaTable(IOAccelDisplayPipeGammaTable2 *table,
                                  bool input,
                                  NVRMDisplayLutUpdate *lut,
                                  DisplayLutBuffer *upload) {
    static constexpr uint32_t kMaxGammaEntries = 0x20000U;
    static constexpr uint32_t kExponentMask = 0x7f800000U;
    static constexpr uint32_t kOne = 0x3f800000U;
    static constexpr uint32_t kNegativeZero = 0x80000000U;
    if (!table) {
        return kIOReturnBadArgument;
    }
    const uint32_t count = table->getTableCount();
    if (!count) {
        return kIOReturnSuccess;
    }
    if (count > kMaxGammaEntries) {
        return kIOReturnBadArgument;
    }

    const bool encode = lut && upload;
    bool fp16 = false;
    if (encode) {
        // Extended input values require one signed encoding for the whole table.
        for (uint32_t i = 0; input && i < count && !fp16; ++i) {
            uint32_t rgb[3];
            if (!table->readEntryBits(i, &rgb[0], &rgb[1], &rgb[2])) {
                return kIOReturnBadArgument;
            }
            for (uint32_t bits : rgb) {
                if (bits > kOne && bits != kNegativeZero) {
                    fp16 = true;
                }
            }
        }
        upload->bytes = sizeof(uint16_t) * 3U * count;
        upload->samples = static_cast<uint16_t *>(IOMalloc(upload->bytes));
        if (!upload->samples) {
            return kIOReturnNoMemory;
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t rgb[3];
        if (!table->readEntryBits(i, &rgb[0], &rgb[1], &rgb[2])) {
            return kIOReturnBadArgument;
        }
        for (uint32_t channel = 0; channel < 3U; ++channel) {
            const auto bits = rgb[channel];
            if ((bits & kExponentMask) == kExponentMask) {
                return kIOReturnBadArgument;
            }
            if (encode) {
                upload->samples[channel * count + i] = fp16 ? f32BitsToFp16(bits) : f32BitsToUnorm16(bits);
            }
        }
    }
    if (lut) {
        lut->enabled = 1U;
    }
    if (!encode) {
        return kIOReturnSuccess;
    }
    lut->entryCount = count;
    lut->bitWidth = 16U;
    lut->isFp16 = fp16;
    lut->red = upload->samples;
    lut->green = lut->red + count;
    lut->blue = lut->green + count;
    return kIOReturnSuccess;
}

__attribute__((noinline)) static void unpackDisplayPipeCscMatrix(IOAccelDisplayPipeTransaction2 *txn,
                                                                 NVRMDisplayFlipRequestEx *req) {
    uint32_t matBits[12] {};
    if (txn->readPipeColorMatrixBits(matBits)) {
        for (uint32_t r = 0; r < 3U; ++r) {
            for (uint32_t c = 0; c < 4U; ++c) {
                req->cscMatrix.m[r][c] = f32BitsToS3_16(matBits[r * 4U + c]);
            }
        }
        req->hasCscMatrix = 1U;
    }
}

static IOReturn prepareDisplayColor(IOAccelDisplayPipeTransaction2 *txn,
                                    uint64_t dirty,
                                    NVRMDisplayFlipRequestEx &req,
                                    DisplayLutBuffer &pre,
                                    DisplayLutBuffer &post) {
    const bool vid = dirty & kDirtyPreCscVid;
    if (vid && !configureInputTransfer(txn->getPipePreCSCLinearizationVID(), req.preLut)) {
        return kIOReturnUnsupported;
    }
    req.hasPreLut = vid || (dirty & (kDirtyPlane0Gamma | kDirtyPipePreGamma));
    // A plane clear can coincide with installing the pipe table. Validate every dirty table.
    auto *plane = (dirty & kDirtyPlane0Gamma) ? txn->getPlaneGammaTable(0U) : nullptr;
    const bool usePlane = !vid && plane && plane->getTableCount();
    if (dirty & kDirtyPlane0Gamma) {
        const auto rc = prepareGammaTable(plane, true, usePlane ? &req.preLut : nullptr, req.commit ? &pre : nullptr);
        if (rc != kIOReturnSuccess) {
            return rc;
        }
    }
    if (dirty & kDirtyPipePreGamma) {
        auto *lut = (vid || usePlane) ? nullptr : &req.preLut;
        const auto rc = prepareGammaTable(txn->getPipePreGammaTable(), true, lut, req.commit ? &pre : nullptr);
        if (rc != kIOReturnSuccess) {
            return rc;
        }
    }
    if (dirty & kDirtyPipeCsc) {
        unpackDisplayPipeCscMatrix(txn, &req);
    }
    if (dirty & kDirtyPipePostGamma) {
        req.hasPostLut = 1U;
        return prepareGammaTable(txn->getPipePostGammaTable(), false, &req.postLut, req.commit ? &post : nullptr);
    }
    return kIOReturnSuccess;
}

static inline int32_t clampInt(int32_t value, int32_t low, int32_t high) {
    return value < low ? low : (value > high ? high : value);
}

__attribute__((noinline)) IOReturn NVDisplayPipe::prepareLayer(NVRMOpenAdapter *adapter,
                                                               IOAccelDisplayPipeTransaction2 *txn,
                                                               uint32_t planeIdx,
                                                               IOAccelResource2 *planeRes,
                                                               const NVRMDisplayHeadInfo &headInfo,
                                                               NVRMDisplayFlipRequestEx &req,
                                                               NVDisplayScanoutPin &pin) {
    auto *ioSurf = txn->getPlaneIOSurface(planeIdx, 0U);
    const bool commit = req.commit;
    const bool tearing = !(txn->getTransactionOptions() & (kOptionVSync | kOptionHSync));
    const bool inputLut = planeIdx == 0U && req.preLut.enabled;
    auto *nvRes = OSDynamicCast(NVResource, planeRes);
    if (nvRes == nullptr ||
        NVResource::resolveStorageResource(planeRes) != planeRes ||
        nvRes->isFallenBackToSysMem() ||
        (accelResFlags1(nvRes) & 0x10U) != 0U) {
        return kIOReturnUnsupported;
    }
    struct MemoryRef {
        NVVidMemory *memory;
        ~MemoryRef() { OSSafeReleaseNULL(memory); }
    } retained {nvRes->retainDisplayMemory()};
    auto *vidMem = retained.memory;
    if (vidMem == nullptr || !vidMem->isScanout()) {
        return kIOReturnUnsupported;
    }

    const uint32_t width = nvRes->getWidth();
    const uint32_t height = nvRes->getHeight();
    if (!width || !height || width > UINT16_MAX || height > UINT16_MAX) {
        return kIOReturnBadArgument;
    }
    NVRMDisplaySurfaceDesc desc {};
    desc.width = width;
    desc.height = height;
    desc.pitch = nvRes->getPitch();
    const NVTexLinearShadowInfo *ls = nvRes->getLinearShadowInfo();
    if (ioSurf != nullptr) {
        if (ioSurf != accelDevCacheSurface(nvRes) ||
            !ioSurf->isDisplayable() ||
            ioSurf->getPlaneCount() > 1U ||
            ioSurf->getPlaneOffset(0U) != 0ULL ||
            ioSurf->getWidth() != width ||
            ioSurf->getHeight() != height ||
            !translateIOSurfacePixelFormat(ioSurf->getPixelFormat(), &desc.pixelFormat) ||
            ls == nullptr ||
            ls->mipLevels != 1U ||
            ls->arrayLen != 1U ||
            ls->is3D ||
            ls->bpp != ioSurf->getBytesPerElement() ||
            ls->bpp != (desc.pixelFormat == NVRM_DISPLAY_FMT_RF16GF16BF16AF16 ? 8U : 4U) ||
            ls->blockWidth != 1U ||
            ls->blockHeight != 1U) {
            return kIOReturnUnsupported;
        }
        const NVTexLinearLevelInfo &level = ls->levels[0];
        if (level.widthEl != width ||
            level.heightEl != height ||
            level.depthEl != 1U ||
            level.tiledOffsetBytes != 0U ||
            level.linearOffsetBytes != 0U ||
            level.blackwellGobKind != 0U ||
            level.zLog2 != 0U ||
            level.tiledRowStrideBytes != desc.pitch) {
            return kIOReturnUnsupported;
        }
        desc.blockLinear = 1U;
        desc.log2GobsPerBlockY = level.yLog2;
    } else if (!nvRes->isFramebuffer() || ls != nullptr) {
        return kIOReturnUnsupported;
    } else {
        desc.pixelFormat = nvRes->framebufferFormat();
    }

    if (inputLut && desc.pixelFormat == NVRM_DISPLAY_FMT_RF16GF16BF16AF16) {
        return kIOReturnUnsupported;
    }

    auto &layer = req.layers[req.layerCount];
    layer.enabled = 1U;
    layer.layerIndex = static_cast<uint8_t>(planeIdx);
    layer.blendMode = (planeIdx == 0U) ? NVRM_DISPLAY_BLEND_OPAQUE : NVRM_DISPLAY_BLEND_PREMULT_ALPHA;
    layer.minPresentInterval = tearing ? 0U : 1U;
    layer.tearing = tearing ? 1U : 0U;

    uint32_t srcBits[4] {};
    int32_t sx = 0;
    int32_t sy = 0;
    int32_t sw = 0;
    int32_t sh = 0;
    if (txn->readPlaneSrcRectBits(planeIdx, srcBits)) {
        sx = f32BitsToInt32(srcBits[0]);
        sy = f32BitsToInt32(srcBits[1]);
        sw = f32BitsToInt32(srcBits[2]);
        sh = f32BitsToInt32(srcBits[3]);
    }
    if (sw <= 0 || sh <= 0) {
        sx = 0;
        sy = 0;
        sw = static_cast<int32_t>(width);
        sh = static_cast<int32_t>(height);
    }
    layer.srcX = static_cast<uint16_t>(clampInt(sx, 0, UINT16_MAX));
    layer.srcY = static_cast<uint16_t>(clampInt(sy, 0, UINT16_MAX));
    layer.srcWidth = static_cast<uint16_t>(clampInt(sw, 1, UINT16_MAX));
    layer.srcHeight = static_cast<uint16_t>(clampInt(sh, 1, UINT16_MAX));

    uint32_t dstBits[4] {};
    int32_t dx = 0;
    int32_t dy = 0;
    int32_t dw = 0;
    int32_t dh = 0;
    if (txn->readPlaneDstRectBits(planeIdx, dstBits)) {
        dx = f32BitsToInt32(dstBits[0]);
        dy = f32BitsToInt32(dstBits[1]);
        dw = f32BitsToInt32(dstBits[2]);
        dh = f32BitsToInt32(dstBits[3]);
    }
    if (dw <= 0 || dh <= 0) {
        dx = 0;
        dy = 0;
        dw = (headInfo.width > 0U) ? static_cast<int32_t>(headInfo.width) : static_cast<int32_t>(width);
        dh = (headInfo.height > 0U) ? static_cast<int32_t>(headInfo.height) : static_cast<int32_t>(height);
    }
    layer.dstX = static_cast<int16_t>(clampInt(dx, INT16_MIN, INT16_MAX));
    layer.dstY = static_cast<int16_t>(clampInt(dy, INT16_MIN, INT16_MAX));
    layer.dstWidth = static_cast<uint16_t>(clampInt(dw, 1, UINT16_MAX));
    layer.dstHeight = static_cast<uint16_t>(clampInt(dh, 1, UINT16_MAX));

    if (layer.srcX + layer.srcWidth > width || layer.srcY + layer.srcHeight > height) {
        return kIOReturnBadArgument;
    }
    if (layer.srcWidth != layer.dstWidth || layer.srcHeight != layer.dstHeight) {
        return kIOReturnUnsupported;
    }
    if (!commit && vidMem->getRmMemory() == nullptr) {
        // Validation may precede the native transaction's prepare and page-in.
        return kIOReturnSuccess;
    }
    if (commit && !nvRes->pinForDisplay(vidMem)) {
        return kIOReturnAborted;
    }
    NVRMDisplaySurfaceHandle *surf = vidMem->acquireDisplaySurface(adapter, desc);
    if (surf == nullptr) {
        if (commit) {
            nvRes->unpinBacking(vidMem);
        }
        return kIOReturnUnsupported;
    }
    nvRes->retain();
    pin = NVDisplayScanoutPin {nvRes, surf, commit ? vidMem : nullptr};
    layer.surface = surf;
    return kIOReturnSuccess;
}

OSDefineMetaClassAndStructors(NVDisplayPipe, super);

bool NVDisplayPipe::init(IOGraphicsAccelerator2 *accel,
                         IOAccelDisplayMachine *dm,
                         IOFramebuffer *fb,
                         unsigned int pipeIndex) {
    auto *owner = OSDynamicCast(NVAccelerator, accel);
    NVRMOpenAdapter *adapter = owner ? owner->getRmAdapter() : nullptr;
    // Dependent indices are local to a controller and can coincide on different GPUs.
    if (!adapter || !fb || nvrm_kpi_display_get_head_for_framebuffer(adapter, fb, &_headIndex) != kIOReturnSuccess) {
        return false;
    }
    _accel = owner;
    _flipLock = IOLockAlloc();
    if (_flipLock == nullptr) {
        _accel = nullptr;
        return false;
    }
    _displayStampIndex = _accel->allocStampIndex(true);
    if (!super::init(accel, dm, fb, pipeIndex)) {
        if (_displayStampIndex >= 0) {
            _accel->freeStampIndex(_displayStampIndex);
            _displayStampIndex = -1;
        }
        IOLockFree(_flipLock);
        _flipLock = nullptr;
        _accel = nullptr;
        return false;
    }

    if (nvrm_kpi_display_register_head_cb(adapter, _headIndex, &NVDisplayPipe::headEventCallback, this) ==
        kIOReturnSuccess) {
        _callbackAdapter = adapter;
        __atomic_store_n(&_callbackRegistered, true, __ATOMIC_RELEASE);
    }
    return true;
}

#ifdef DEBUG
static bool displayDebugEnabled() {
    static int cached = -1;
    int enabled = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (enabled < 0) {
        int flag = 0;
        enabled = PE_parse_boot_argn("-nvrmdbg", &flag, sizeof(flag));
        __atomic_store_n(&cached, enabled, __ATOMIC_RELAXED);
    }
    return enabled;
}
#endif

void NVDisplayPipe::headEventCallback(void *context, uint32_t headIndex, uint32_t eventType, uint64_t data) {
    auto *self = static_cast<NVDisplayPipe *>(context);
    if (self == nullptr || headIndex != self->_headIndex) {
        return;
    }
    if (eventType == NVRM_DISPLAY_EVENT_MODESET) {
        {
            NVScopedLock guard(self->_flipLock);
            if (data > self->_quiescedThrough) {
                self->_quiescedThrough = data;
            }
        }
        self->retireCompletedPins();
    }
    if (eventType == NVRM_DISPLAY_EVENT_MODESET ||
        (eventType == NVRM_DISPLAY_EVENT_FLIP_OCCURRED && __atomic_load_n(&self->_txnIntrEnabled, __ATOMIC_ACQUIRE))) {
        self->signalTransactionInterrupt(nullptr);
    }
}

void NVDisplayPipe::unregisterHeadCallback() {
    if (__atomic_exchange_n(&_callbackRegistered, false, __ATOMIC_ACQ_REL)) {
        nvrm_kpi_display_unregister_head_cb(_callbackAdapter, _headIndex, &NVDisplayPipe::headEventCallback, this);
        _callbackAdapter = nullptr;
    }
}

void NVDisplayPipe::releaseScanoutPin(NVDisplayScanoutPin &pin) {
    NVRMOpenAdapter *adapter = (_accel != nullptr) ? _accel->getRmAdapter() : nullptr;
    if (pin.surf != nullptr && adapter != nullptr) {
        nvrm_kpi_display_surface_destroy(adapter, pin.surf);
    }
    if (pin.res != nullptr) {
        if (pin.prepared != nullptr) {
            pin.res->unpinBacking(pin.prepared);
        }
        pin.res->release();
    }
    memset(&pin, 0, sizeof(pin));
}

void NVDisplayPipe::free() {
    NVAccelerator *accel = _accel;
    if (accel) {
        accel->retain();
    }
    const int stamp = _displayStampIndex;
    IOLock *lock = _flipLock;
    if (lock) {
        willPowerOff();
    }
    unregisterHeadCallback();
    NVDisplayScanoutPin retireDrop[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    NVDisplayScanoutPin activeDrop[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    if (_flipLock != nullptr) {
        IOLockLock(_flipLock);
        for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            retireDrop[i] = _retirePins[i];
            activeDrop[i] = _activePins[i];
        }
        memset(_retirePins, 0, sizeof(_retirePins));
        memset(_activePins, 0, sizeof(_activePins));
        IOLockUnlock(_flipLock);
        for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            releaseScanoutPin(retireDrop[i]);
            releaseScanoutPin(activeDrop[i]);
        }
    }
    // The superclass drains its queue and may still signal our stamp during free.
    super::free();
    if (lock) {
        IOLockFree(lock);
    }
    if (accel) {
        if (stamp >= 0) {
            accel->freeStampIndex(stamp);
        }
        accel->release();
    }
}

OSObject *NVDisplayPipe::copyCapabilities() {
    // CoreDisplay caches pipe capabilities before an offline connector can be hotplugged.
    const bool supported = _accel && _displayStampIndex >= 0 && __atomic_load_n(&_callbackRegistered, __ATOMIC_ACQUIRE);
    auto *caps = OSDictionary::withCapacity(2);
    auto *value = supported ? kOSBooleanTrue : kOSBooleanFalse;
    if (caps && (!caps->setObject("DisplayPipeSupported", value) || !caps->setObject("TransactionsSupported", value))) {
        caps->release();
        return nullptr;
    }
    return caps;
}

static bool translateFramebufferFormat(uint32_t pipeFormat, uint16_t bytesPerPixel, uint32_t *format) {
    if (pipeFormat == 0x0FU && bytesPerPixel == 4U) {
        *format = NVRM_DISPLAY_FMT_A2R10G10B10;
    } else if (pipeFormat == 4U && (bytesPerPixel == 4U || bytesPerPixel == 8U)) {
        *format = bytesPerPixel == 8U ? NVRM_DISPLAY_FMT_RF16GF16BF16AF16 : NVRM_DISPLAY_FMT_A8R8G8B8;
    } else {
        return false;
    }
    return true;
}

IOAccelMemory *NVDisplayPipe::initFramebufferResource(unsigned int bufferIndex, IOAccelResource2 *res) {
    if (bufferIndex != 0U || res == nullptr || _accel == nullptr) {
        return nullptr;
    }
    const uint16_t width = accelField<uint16_t>(res, kAccelResFbWidthOff);
    const uint16_t height = accelField<uint16_t>(res, kAccelResFbHeightOff);
    const uint64_t rowBytes = accelField<uint64_t>(res, kAccelResFbRowBytesOff);
    const uint64_t totalBytes = accelField<uint64_t>(res, kAccelResFbTotalBytesOff);
    if (width == 0U ||
        height == 0U ||
        rowBytes == 0ULL ||
        rowBytes > UINT32_MAX ||
        totalBytes == 0ULL ||
        totalBytes > UINT64_MAX - 4095ULL) {
        return nullptr;
    }
    const uint64_t allocBytes = (totalBytes + 4095ULL) & ~4095ULL;
    auto *nvRes = OSDynamicCast(NVResource, res);
    uint32_t format = 0;
    const uint16_t bpp = accelField<uint16_t>(res, kAccelResFbBytesPerPixelOff);
    if (!nvRes ||
        !translateFramebufferFormat(accelField<uint32_t>(this, kAccelPipeFbFormatOff), bpp, &format) ||
        rowBytes < static_cast<uint64_t>(width) * bpp ||
        rowBytes * height > totalBytes) {
        return nullptr;
    }
    nvRes->setFramebufferGeometry(width, height, static_cast<uint32_t>(rowBytes), format);
    NVVidMemory *vidMem = NVVidMemory::withAccelerator(_accel);
    if (vidMem == nullptr) {
        return nullptr;
    }
    if (!vidMem->init(
            _accel, nullptr, res, allocBytes, reinterpret_cast<void *>(static_cast<uintptr_t>(kNVResFlagScanout)))) {
        vidMem->release();
        return nullptr;
    }
    return vidMem;
}

void NVDisplayPipe::displayModeWillChange() {
    __atomic_store_n(&_modeChanging, true, __ATOMIC_RELEASE);
    signalTransactionInterrupt(nullptr);
    super::displayModeWillChange();
}

void NVDisplayPipe::displayModeDidChange() {
    retireCompletedPins();
    __atomic_store_n(&_modeChanging, false, __ATOMIC_RELEASE);
    super::displayModeDidChange();
}

void NVDisplayPipe::enableTransactionInterrupt() {
    __atomic_store_n(&_txnIntrEnabled, true, __ATOMIC_RELEASE);
    if (!_accel || !_flipLock) {
        return;
    }
    uint64_t seq = 0;
    bool quiesced = false;
    {
        NVScopedLock guard(_flipLock);
        seq = _activeTxnSeq;
        quiesced = seq != 0ULL && _quiescedThrough >= seq;
    }
    if (quiesced ||
        __atomic_load_n(&_poweredOff, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&_modeChanging, __ATOMIC_ACQUIRE) ||
        (seq && nvrm_kpi_display_get_completed_flip_seq(_accel->getRmAdapter(), _headIndex) >= seq)) {
        signalTransactionInterrupt(nullptr);
    }
}

void NVDisplayPipe::disableTransactionInterrupt() { __atomic_store_n(&_txnIntrEnabled, false, __ATOMIC_RELEASE); }

int32_t NVDisplayPipe::getStampIndex() const { return _displayStampIndex; }

void NVDisplayPipe::beginTransaction(IOAccelEvent *ev) {
    if (_displayStampIndex < 0 || _accel == nullptr || ev == nullptr) {
        return;
    }
    NVEventMachine *em = _accel->getEventMachine();
    if (em == nullptr) {
        return;
    }
    em->incrementStamp(_displayStampIndex);
    em->setEventStamp(_displayStampIndex, ev);
}

void NVDisplayPipe::signalTransactionComplete(IOAccelEvent *ev) {
    if (_displayStampIndex < 0 || _accel == nullptr || ev == nullptr) {
        return;
    }
    NVEventMachine *em = _accel->getEventMachine();
    if (em == nullptr) {
        return;
    }
    vendevtCommandRec cmdRec {};
    cmdRec.stampIndex = -1;
    em->writeEventStampCommand(_displayStampIndex, nullptr, ev, &cmdRec);
    if (cmdRec.stampIndex != _displayStampIndex) {
        return;
    }
    publishDisplayStamp(cmdRec.value);
}

void NVDisplayPipe::publishDisplayStamp(uint32_t value) {
    if (!_accel) {
        return;
    }
    NVEventMachine *em = _accel->getEventMachine();
    if (!em || _displayStampIndex < 0) {
        return;
    }
    auto *stampBase = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    const uint32_t stampOff = _accel->getStampOffset(_displayStampIndex);
    if (stampBase != nullptr && stampOff != UINT32_MAX) {
        auto *stampPtr = reinterpret_cast<volatile uint32_t *>(stampBase + stampOff);
        uint32_t cur = __atomic_load_n(stampPtr, __ATOMIC_ACQUIRE);
        while (static_cast<int32_t>(value - cur) > 0) {
            if (__atomic_compare_exchange_n(stampPtr, &cur, value, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                break;
            }
        }
    }
    em->signalStamp(_displayStampIndex, value);
    _accel->signalStampsUpdated();
}

void NVDisplayPipe::willPowerOff() {
    __atomic_store_n(&_poweredOff, true, __ATOMIC_RELEASE);
    signalTransactionInterrupt(nullptr);
}

void NVDisplayPipe::didPowerOn() {
    retireCompletedPins();
    __atomic_store_n(&_poweredOff, false, __ATOMIC_RELEASE);
    signalTransactionInterrupt(nullptr);
}

void NVDisplayPipe::framebufferTerminated() {
    willPowerOff();
    retireCompletedPins();
    bool idle = false;
    {
        NVScopedLock guard(_flipLock);
        idle = !_activeTxnSeq;
    }
    if (idle) {
        unregisterHeadCallback();
    }
    super::framebufferTerminated();
}

bool NVDisplayPipe::transactionsEnabled() const {
    return _accel &&
           _flipLock &&
           _accel->getRmAdapter() &&
           _displayStampIndex >= 0 &&
           !__atomic_load_n(&_modeChanging, __ATOMIC_ACQUIRE) &&
           !__atomic_load_n(&_poweredOff, __ATOMIC_ACQUIRE) &&
           __atomic_load_n(&_callbackRegistered, __ATOMIC_ACQUIRE);
}

IOReturn NVDisplayPipe::executeTransaction(IOAccelDisplayPipeTransaction2 *txn, bool commit, uint64_t *outFlipSeq) {
    if (outFlipSeq != nullptr) {
        *outFlipSeq = 0ULL;
    }
    if (txn == nullptr) {
        return kIOReturnBadArgument;
    }
    if (!transactionsEnabled()) {
        return commit ? kIOReturnAborted : kIOReturnNotReady;
    }

    NVRMOpenAdapter *adapter = _accel->getRmAdapter();
    NVRMDisplayHeadInfo headInfo {};
    if (nvrm_kpi_display_get_head_info(adapter, _headIndex, &headInfo) != kIOReturnSuccess || headInfo.active == 0U) {
        return commit ? kIOReturnAborted : kIOReturnNotReady;
    }

    // Per-frame blanking bounds carry no surface update. VRR enablement comes from the selected timing.
    uint64_t dirty = txn->getTransactionDirtyBits() & ~kDirtyVerticalBlanking;
    if (dirty == kDirtyTimestamp) {
        if (!txn->getPlaneIOSurface(0U, 0U)) {
            return kIOReturnUnsupported;
        }
        dirty |= kDirtyPlane0;
    }
    if (dirty & (kDirtyPlane1Gamma | kDirtyPostCscVid)) {
        return kIOReturnUnsupported;
    }

    auto *req = static_cast<NVRMDisplayFlipRequestEx *>(IOMallocZero(sizeof(NVRMDisplayFlipRequestEx)));
    if (!req) {
        return kIOReturnNoMemory;
    }
    uint64_t flipSeq = 0;
    req->headIndex = _headIndex;
    req->commit = commit;
    req->outFlipSeq = &flipSeq;
    req->readerOwner = static_cast<OSObject *>(this);

    DisplayLutBuffer pre, post;
    IOReturn rc = prepareDisplayColor(txn, dirty, *req, pre, post);
    NVDisplayScanoutPin newPins[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    bool unwired = false;
    for (uint32_t p = 0; rc == kIOReturnSuccess && p < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++p) {
        if (!(dirty & (kDirtyPlane0 << p))) {
            continue;
        }
        auto *res = txn->getPlaneResource(p, 0U);
        if (!res) {
            if (p == 0U) {
                rc = kIOReturnUnsupported;
                break;
            }
            NVScopedLock guard(_flipLock);
            if (_activePins[p].surf) {
                req->layers[req->layerCount++].layerIndex = static_cast<uint8_t>(p);
            }
            continue;
        }
        rc = prepareLayer(adapter, txn, p, res, headInfo, *req, newPins[p]);
        if (newPins[p].surf) {
            ++req->layerCount;
        } else {
            unwired = true;
        }
    }
    const bool hasWork = req->layerCount || req->hasCscMatrix || req->hasPreLut || req->hasPostLut;
    if (rc == kIOReturnSuccess && hasWork && !unwired) {
        if (commit) {
            NVEventMachine *events = _accel->getEventMachine();
            const auto *waitEvent =
                reinterpret_cast<const IOAccelEvent *>(reinterpret_cast<const uint8_t *>(txn) + kAccelTxnWaitEventOff);
            if (!events || !events->isEventHardwareComplete(waitEvent)) {
                rc = kIOReturnAborted;
            }
        }
        if (rc == kIOReturnSuccess) {
            rc = nvrm_kpi_display_flip_ex(adapter, req);
        }
    }
    if (commit && rc == kIOReturnSuccess) {
        {
            NVScopedLock guard(_flipLock);
            for (uint32_t i = 0; i < req->layerCount; ++i) {
                const auto p = req->layers[i].layerIndex;
                _retirePins[p] = _activePins[p];
                _activePins[p] = newPins[p];
            }
            if (flipSeq != 0ULL) {
                _activeTxnSeq = flipSeq;
            }
        }
        if (outFlipSeq != nullptr) {
            *outFlipSeq = flipSeq;
        }
    } else {
        for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            releaseScanoutPin(newPins[i]);
        }
    }
    IOFree(req, sizeof(NVRMDisplayFlipRequestEx));

    return rc;
}

IOReturn NVDisplayPipe::validateTransaction(IOAccelDisplayPipeTransaction2 *txn) {
    return executeTransaction(txn, false, nullptr);
}

IOReturn NVDisplayPipe::performTransaction(IOAccelDisplayPipeTransaction2 *txn) {
    uint64_t flipSeq = 0ULL;
    IOReturn rc = kIOReturnAborted;
    if (transactionsEnabled()) {
        // NotReady leaves this queue entry asleep until the next transaction interrupt.
        if (!retireCompletedPins()) {
            return kIOReturnNotReady;
        }
        rc = executeTransaction(txn, true, &flipSeq);
        if (rc == kIOReturnBusy && retireCompletedPins()) {
            rc = executeTransaction(txn, true, &flipSeq);
        }
        if (rc == kIOReturnBusy) {
            return kIOReturnNotReady;
        }
    }
    if (rc == kIOReturnNotReady || rc == kIOReturnAborted) {
#ifdef DEBUG
        if (txn && displayDebugEnabled()) {
            NVGFX_LOG(
                "head[%u] transaction aborted rc=0x%x dirty=0x%llx", _headIndex, rc, txn->getTransactionDirtyBits());
        }
#endif
        return kIOReturnAborted;
    }
    if (rc == kIOReturnSuccess) {
        if (flipSeq == 0ULL) {
            completeTransaction(txn);
        } else if (nvrm_kpi_display_get_completed_flip_seq(_accel->getRmAdapter(), _headIndex) >= flipSeq) {
            // The worker may have signaled before the accepted pins were published.
            retireCompletedPins();
            signalTransactionInterrupt(nullptr);
        }
    }
    return rc;
}

bool NVDisplayPipe::retireCompletedPins() {
    NVDisplayScanoutPin retired[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    NVDisplayScanoutPin inactive[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    {
        NVScopedLock guard(_flipLock);
        NVRMOpenAdapter *adapter = _accel ? _accel->getRmAdapter() : nullptr;
        const bool quiesced = _quiescedThrough != 0 && _quiescedThrough >= _activeTxnSeq;
        if (_activeTxnSeq &&
            !quiesced &&
            (!adapter || nvrm_kpi_display_get_completed_flip_seq(adapter, _headIndex) < _activeTxnSeq)) {
            return false;
        }
        for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            retired[i] = _retirePins[i];
            _retirePins[i] = NVDisplayScanoutPin {};
            if (quiesced) {
                inactive[i] = _activePins[i];
                _activePins[i] = NVDisplayScanoutPin {};
            }
        }
        if (quiesced) {
            _activeTxnSeq = 0;
        }
    }
    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        releaseScanoutPin(retired[i]);
        releaseScanoutPin(inactive[i]);
    }
    return true;
}

bool NVDisplayPipe::isTransactionComplete(IOAccelDisplayPipeTransaction2 *txn) {
    (void)txn;
    return retireCompletedPins() ||
           __atomic_load_n(&_poweredOff, __ATOMIC_ACQUIRE) ||
           __atomic_load_n(&_modeChanging, __ATOMIC_ACQUIRE);
}

OSDefineMetaClassAndStructors(NVShared, super);

NVShared *NVShared::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    auto *s = OSTypeAlloc(NVShared);
    if (s == nullptr) {
        return nullptr;
    }
    s->_accel = accel;
    return s;
}

void NVShared::free() {
    _accel = nullptr;
    super::free();
}

OSDefineMetaClassAndStructors(NVTask, super);

NVTask *NVTask::withAccelerator(NVAccelerator *accel, bool isKernel) {
    if (!accel || (!isKernel && !accel->getRmAdapter())) {
        return nullptr;
    }

    IORangeAllocator *vaAlloc =
        IORangeAllocator::withRange(kGpuVaLimit - 1ULL, 65536ULL, 512U, IORangeAllocator::kLocking);
    if (vaAlloc == nullptr) {
        return nullptr;
    }
    if (!vaAlloc->allocateRange(0ULL, kGpuVaStart)) {
        vaAlloc->release();
        return nullptr;
    }

    auto *t = OSTypeAlloc(NVTask);
    if (t == nullptr) {
        vaAlloc->release();
        return nullptr;
    }

    // createUserGPUTask()/createKernelGPUTask() callers expect an already-initialized IOAccelTask.
    const bool ok = t->IOAccelTask::init(accel, 1U, &vaAlloc);
    vaAlloc->release();
    if (!ok) {
        t->release();
        return nullptr;
    }

    t->_taskInitialized = true;
    t->_accel = accel;
    t->_fallbackChLock = IOLockAlloc();

    if (!isKernel) {
        const IOReturn vasRc = nvrm_kpi_vaspace_alloc(accel->getRmAdapter(), 0, 0, &t->_rmVaspace);
        if (vasRc != kIOReturnSuccess || !t->_rmVaspace) {
            NVGFX_LOG("NVTask: vaspace_alloc failed (0x%x)", vasRc);
            t->release();
            return nullptr;
        }
        if (accel->getStampRmMemory() != nullptr && accel->getStampMemSize() > 0) {
            uint64_t mappedVa = 0;
            const IOReturn mapRc = nvrm_kpi_map_gpu_va(accel->getRmAdapter(),
                                                       t->_rmVaspace,
                                                       accel->getStampRmMemory(),
                                                       0,
                                                       0,
                                                       accel->getStampMemSize(),
                                                       0,
                                                       &mappedVa);
            if (mapRc == kIOReturnSuccess) {
                t->_stampGpuVa = mappedVa;
            } else {
                NVGFX_LOG("NVTask: map stamp page into user VASpace failed (0x%x)", mapRc);
            }
            if (accel->getTsPoolRmMemory() != nullptr && accel->getTsPoolSize() > 0) {
                uint64_t tsMappedVa = 0;
                const IOReturn tsMapRc = nvrm_kpi_map_gpu_va(accel->getRmAdapter(),
                                                             t->_rmVaspace,
                                                             accel->getTsPoolRmMemory(),
                                                             0,
                                                             0,
                                                             accel->getTsPoolSize(),
                                                             0,
                                                             &tsMappedVa);
                if (tsMapRc == kIOReturnSuccess) {
                    t->_tsPoolGpuVa = tsMappedVa;
                }
            }
        }
    }
    return t;
}

class NVExternalMapOperation {
public:
    explicit NVExternalMapOperation(NVAccelerator *accel)
        : _accel(accel && accel->beginExternalMapOperation() ? accel : nullptr) {
        if (_accel) {
            _accel->retain();
        }
    }
    ~NVExternalMapOperation() {
        if (_accel) {
            _accel->endExternalMapOperation();
            _accel->release();
        }
    }
    NVExternalMapOperation(const NVExternalMapOperation &) = delete;
    NVExternalMapOperation &operator=(const NVExternalMapOperation &) = delete;

private:
    NVAccelerator *_accel;
};

void NVTask::release() const {
    NVExternalMapOperation guard(_accel);
    super::release();
}

void NVTask::free() {
    NVExternalMapOperation guard(_accel);
    if (_fallbackChannel != nullptr) {
        _fallbackChannel->shutdown();
        OSSafeReleaseNULL(_fallbackChannel);
    }
    if (_fallbackChLock != nullptr) {
        IOLockFree(_fallbackChLock);
        _fallbackChLock = nullptr;
    }
    if (_taskInitialized) {
        // Release GPU page-table mappings while _rmVaspace is still valid.
        freeAllGPUMappings();
    }

    if (_rmVaspace != nullptr && _accel != nullptr && _accel->getRmAdapter() != nullptr) {
        if (_tsPoolGpuVa != 0 && _accel->getTsPoolRmMemory() != nullptr) {
            nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), _rmVaspace, _accel->getTsPoolRmMemory(), _tsPoolGpuVa);
            _tsPoolGpuVa = 0;
        }
        if (_stampGpuVa != 0 && _accel->getStampRmMemory() != nullptr) {
            nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), _rmVaspace, _accel->getStampRmMemory(), _stampGpuVa);
            _stampGpuVa = 0;
        }
        nvrm_kpi_vaspace_free(_accel->getRmAdapter(), _rmVaspace);
        _rmVaspace = nullptr;
    }
    _accel = nullptr;
    if (_taskInitialized) {
        super::free();
    } else {
        OSObject::free();
    }
}

NVChannel *NVTask::acquireFallbackChannel() {
    if (_accel == nullptr || _fallbackChLock == nullptr) {
        return nullptr;
    }
    IOLockLock(_fallbackChLock);
    if (_fallbackChannel == nullptr) {
        _fallbackChannel =
            NVChannel::withAccelerator(_accel, NVRM_ENGINE_GR, 1024U, _rmVaspace, _stampGpuVa, true, _tsPoolGpuVa);
    }
    NVChannel *ch = _fallbackChannel;
    if (ch != nullptr) {
        ch->retain();
    }
    IOLockUnlock(_fallbackChLock);
    return ch;
}

uint64_t NVTask::allocate(IOAccelMemoryMap const *map) {
    static constexpr uint8_t kFixedAddress = 1U << 6;
    if (map && !(accelMemMapFlagsHi(map) & kFixedAddress)) {
        const uint64_t len = map->getLength();
        uint64_t &alignment = accelMemMapAlign(const_cast<IOAccelMemoryMap *>(map));
        const uint64_t saved = alignment;
        // Preserve the caller's minimum alignment if the preferred VA range is exhausted.
        constexpr uint64_t pages[] {kHugePageSizeBytes, kBigPageSizeBytes};
        for (uint64_t page : pages) {
            if (saved >= page || len < page || (page == kHugePageSizeBytes && (len & kHugePageMask)))
                continue;
            alignment = page;
            const uint64_t addr = super::allocate(map);
            alignment = saved;
            if (addr)
                return addr;
        }
    }
    return super::allocate(map);
}

OSDefineMetaClassAndStructors(NVResource, super);

NVResource *NVResource::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    auto *r = OSTypeAlloc(NVResource);
    if (r == nullptr) {
        return nullptr;
    }
    r->_dirtyLock = IOLockAlloc();
    if (r->_dirtyLock == nullptr) {
        r->release();
        return nullptr;
    }
    r->_accel = accel;
    return r;
}

void NVResource::releaseSysPagingMappings() {
    IOAccelSysMemory *sysMem = accelResSysMemory(this);
    if (auto *nvSys = OSDynamicCast(NVSysMemory, sysMem)) {
        nvSys->releasePagingMapping(false);
    }
    IOAccelMemory *gpuMem = accelResMemory(this);
    if (gpuMem != sysMem) {
        if (auto *nvSysGpu = OSDynamicCast(NVSysMemory, gpuMem)) {
            nvSysGpu->releasePagingMapping(false);
        }
    }
}

void NVAccelerator::redirectBar1Mappings(bool redirect) {
    NVScopedLock guard(_mappingLock);
    for (auto *res = _bar1Resources; res; res = res->_bar1Next) {
        if (res->_bar1UserDesc)
            res->_bar1UserDesc->redirect(kernel_task, redirect);
        if (res->_apertureDesc)
            res->_apertureDesc->redirect(kernel_task, redirect);
    }
}

void NVResource::setBar1Range(IOMemoryDescriptor *&range, IOMemoryDescriptor *desc) {
    if (!_accel)
        return;
    NVScopedLock guard(_accel->_mappingLock);
    if (range == desc)
        return;
    // List membership owns one vote across both CPU aliases.
    bool put = false;
    auto *adapter = _accel->_rmAdapter;
    if (!_bar1Prev && _accel->_gpuInfo.runtimePower) {
        guard.unlock();
        if (!nvrm_kpi_runtime_get(adapter, true)) {
            desc->release();
            return;
        }
        guard.lock();
        put = _bar1Prev != nullptr;
    }
    auto *old = range;
    range = desc;
    if (!_bar1Prev) {
        _bar1Prev = &_accel->_bar1Resources;
        _bar1Next = *_bar1Prev;
        if (_bar1Next)
            _bar1Next->_bar1Prev = &_bar1Next;
        *_bar1Prev = this;
    } else if (!_bar1UserDesc && !_apertureDesc) {
        *_bar1Prev = _bar1Next;
        if (_bar1Next)
            _bar1Next->_bar1Prev = _bar1Prev;
        _bar1Next = nullptr;
        _bar1Prev = nullptr;
        put = _accel->_gpuInfo.runtimePower;
    }
    guard.unlock();
    OSSafeReleaseNULL(old);
    if (put)
        nvrm_kpi_runtime_put(adapter, true);
}

void NVResource::releaseBar1UserMapping() {
    _bar1UserVa = 0;
    OSSafeReleaseNULL(_bar1UserMap);
    setBar1Range(_bar1UserDesc, nullptr);
    if (_bar1PinnedVidMem) {
        _bar1PinnedVidMem->complete();
        OSSafeReleaseNULL(_bar1PinnedVidMem);
    }
}

void NVResource::releaseStatusUserMapping() {
    _statusUserVa = 0;
    OSSafeReleaseNULL(_statusUserMap);
}

bool NVResource::isGpuBackedBySysmem() const {
    // CPU cache mode cannot establish the volatility of all GPU aliases.
    return _fallenBackToSysMem || !OSDynamicCast(NVVidMemory, accelResMemory(this));
}

void NVResource::free() {
    releaseSysPagingMappings();
    releaseBar1UserMapping();
    releaseStatusUserMapping();
    removeFromAperture();
    if (_linearShadowInfo != nullptr) {
        IOFree(_linearShadowInfo, sizeof(NVTexLinearShadowInfo));
        _linearShadowInfo = nullptr;
    }
    if (_multiPlaneInfo) {
        IOFree(_multiPlaneInfo, sizeof(*_multiPlaneInfo));
        _multiPlaneInfo = nullptr;
    }
    OSSafeReleaseNULL(_savedVidMem);
    _fallenBackToSysMem = false;
    if (_dirtyLock != nullptr) {
        IOLockFree(_dirtyLock);
        _dirtyLock = nullptr;
    }
    _accel = nullptr;
    super::free();
}

static void mergeResourceEvents(
    NVChannel *channel, IOAccelResource2 *res, uint8_t type, IOAccelEvent *merged, bool isWrite, bool *foreign) {
    if ((accelResFlags0(res) & 0x10U) != 0) {
        if (auto *ev = accelResSharedEvent(res)) {
            channel->mergeDependency(ev, merged, foreign);
        }
    } else if (auto *map = accelResPrimaryMap(res)) {
        if ((accelMemMapFlagsByte(map) & 0x04U) != 0) {
            channel->mergeDependency(accelMemMapEvent(map), merged, foreign);
        }
    }

    if ((type & 0x0FU) != 0 && type != 0x0AU) {
        return;
    }
    const bool alt = (accelResFlags1(res) & 0x10U) && !(accelField<uint8_t>(res, 0x98) & 0x02U);
    auto *events = reinterpret_cast<IOAccelEvent *>(alt ? accelResAltRo(res) : accelResSharedRo(res));
    if (!events) {
        return;
    }
    const uint8_t reader = alt ? 0U : accelField<uint8_t>(res, 0x15);
    const uint8_t writer = alt ? 1U : accelField<uint8_t>(res, 0x16);
    if (isWrite && reader < 4U) {
        channel->mergeDependency(&events[reader], merged, foreign);
    }
    if (writer < 4U && (!isWrite || writer != reader)) {
        channel->mergeDependency(&events[writer], merged, foreign);
    }
}

IOAccelResource2 *nvMergeResourceEventsIntoBarrier(
    NVChannel *channel, IOAccelResource2 *res, IOAccelEvent *merged, bool isWrite, bool *foreign) {
    // The three backing links have four event owners, including the storage itself.
    for (uint32_t depth = 0; res; ++depth) {
        const uint8_t type = accelResType(res);
        if (channel && merged) {
            mergeResourceEvents(channel, res, type, merged, isWrite, foreign);
        }
        if (depth == 3U) {
            break;
        }
        IOAccelResource2 *next = nullptr;
        if (type == 0x82U) {
            next = accelResSurfaceStore(res);
        } else if (type == 0x04U) {
            next = accelResAliasParent(res);
        } else if (type == 0x01U) {
            next = accelResSubResParent(res);
        }
        if (!next || next == res) {
            break;
        }
        res = next;
    }
    return res;
}

IOAccelResource2 *NVResource::resolveStorageResource(IOAccelResource2 *res) {
    return nvMergeResourceEventsIntoBarrier(nullptr, res, nullptr, false);
}

bool NVResource::hasPitchLinearCache() const {
    return _linearShadowInfo && !(_nvResFlags & kNVResFlagBlockLinear) && accelDevCacheSurface(this);
}

uint32_t NVResource::getLinearPitch() const {
    if (_linearShadowInfo != nullptr && _linearShadowInfo->levels[0].linearRowPitch != 0) {
        return _linearShadowInfo->levels[0].linearRowPitch;
    }
    return _pitch;
}

bool NVResource::resolveDisplayPixelFormat(uint32_t *outFmt) const {
    if (outFmt == nullptr) {
        return false;
    }
    if (_framebuffer) {
        *outFmt = _framebufferFormat;
        return true;
    }
    const auto *surface = accelDevCacheSurface(this);
    return surface && translateIOSurfacePixelFormat(surface->getPixelFormat(), outFmt);
}

IOAccelMemory *NVResource::preparedMemory() const {
    auto *memory = accelResMemory(this);
    return memory ? memory : accelResSysMemory(this);
}

bool NVResource::initSurfaceBuffer(IOAccelSurface *surface,
                                   unsigned int width,
                                   unsigned int height,
                                   unsigned int pitch,
                                   unsigned int format,
                                   unsigned int flags) {
    if (!super::initSurfaceBuffer(surface, width, height, pitch, format, flags)) {
        return false;
    }
    _width = width;
    _height = height;
    _pitch = pitch;
    return true;
}

bool NVResource::initialize(IOAccelNewResourceArgs *args, unsigned long long argsSize) {
    if (!super::initialize(args, argsSize)) {
        return false;
    }
    const bool preserveIosurfaceCache = !args && accelResType(this) == 0xC0U;
    if (!preserveIosurfaceCache) {
        _nvResFlags = 0;
        if (_multiPlaneInfo) {
            IOFree(_multiPlaneInfo, sizeof(*_multiPlaneInfo));
            _multiPlaneInfo = nullptr;
        }
        if (_linearShadowInfo) {
            IOFree(_linearShadowInfo, sizeof(NVTexLinearShadowInfo));
            _linearShadowInfo = nullptr;
        }
    }
    clearDirtyTracking();
    if (args && argsSize >= (kAccelNewResVendorOff + 2U * sizeof(uint32_t))) {
        const uint32_t *vendor = accelNewResVendor(args);
        if (vendor[0] == kNVResArgsMagic) {
            constexpr uint32_t userFlags = kNVResFlagBar1CpuVisible |
                                           kNVResFlagCompressed |
                                           kNVResFlagBlockLinear |
                                           kNVResFlagLinearShadow |
                                           kNVResFlagDepthZ16 |
                                           kNVResFlagDepthZ24S8 |
                                           kNVResFlagDepthZ32F |
                                           kNVResFlagDepthZ32FS8 |
                                           kNVResFlagStencilS8 |
                                           kNVResFlagManagedConstants |
                                           kNVResFlagStatusPage;
            _nvResFlags = vendor[1] & userFlags;
            if ((vendor[1] & kNVResFlagAppBar1) ||
                ((_nvResFlags & kNVResFlagBar1CpuVisible) && _nvResFlags != kNVResFlagBar1CpuVisible)) {
                return false;
            }
            if ((_nvResFlags & kNVResFlagLinearShadow) != 0 &&
                argsSize >= (kAccelNewResLinShadowOff + sizeof(NVTexLinearShadowInfo))) {
                const NVTexLinearShadowInfo *srcInfo = accelNewResLinShadow(args);
                if (srcInfo->bpp > 0 &&
                    srcInfo->mipLevels >= 1U &&
                    srcInfo->mipLevels <= kNVTexMaxMipLevels &&
                    srcInfo->arrayLen >= 1U) {
                    _linearShadowInfo = static_cast<NVTexLinearShadowInfo *>(IOMalloc(sizeof(NVTexLinearShadowInfo)));
                    if (_linearShadowInfo) {
                        memcpy(_linearShadowInfo, srcInfo, sizeof(NVTexLinearShadowInfo));
                    }
                }
            }
        }
    }
    if ((_nvResFlags & kNVResFlagBar1CpuVisible) != 0) {
        // RM clears BAR1 before publication. A later clear would overwrite CPU writes.
        accelResFlags1(this) &= static_cast<uint8_t>(~0x08U);
    } else if ((accelResType(this) & 0x40U) != 0 && accelDevCacheSurface(this) == nullptr) {
        // Preserve IOSurface displayable non-evictable flags. Allow other VRAM resources to fall back under pressure.
        accelResFlags0(this) |= 0x01U;
    }
    return true;
}

void *NVResource::getMemoryAllocParameter() { return reinterpret_cast<void *>(static_cast<uintptr_t>(_nvResFlags)); }

static IOMemoryDescriptor *createBar1Descriptor(NVVidMemory *vidMem) {
    uint64_t length = 0;
    const uint64_t address = vidMem->getPhysicalSegment(0, &length);
    const auto bytes = vidMem->getLength();
    if (!address || !bytes || length < bytes)
        return nullptr;
    return IOMemoryDescriptor::withAddressRange(address, bytes, kIODirectionInOut | kIOMemoryMapperNone, nullptr);
}

bool NVResource::allocMemory(IOAccelShared2 *shared) {
    if (!super::allocMemory(shared)) {
        return false;
    }
    if ((_nvResFlags & kNVResFlagStatusPage) != 0) {
        if (!shared || !_accel) {
            return false;
        }
        IOMemoryDescriptor *statusMd = _accel->getStatusPageMem();
        task_t userTask = accelSharedTask(shared);
        if (!statusMd || !userTask) {
            return false;
        }
        IOMemoryMap *map = statusMd->createMappingInTask(userTask, 0, kIOMapAnywhere | kIOMapReadOnly);
        if (!map || map->getVirtualAddress() == 0) {
            OSSafeReleaseNULL(map);
            return false;
        }
        releaseStatusUserMapping();
        _statusUserMap = map;
        _statusUserVa = static_cast<uint64_t>(map->getVirtualAddress());
        return true;
    }
    auto *vidMem = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (!vidMem) {
        return (_nvResFlags & kNVResFlagBar1CpuVisible) == 0;
    }
    if (!vidMem->isBar1CpuVisible()) {
        accelResFlags1(this) |= 0x08U;
        if (!_nvResFlags && !accelResSysMemory(this) && !accelDevCacheSurface(this)) {
            // Plain private storage acquires residency on the first GPU binding or preparation.
            return true;
        }
    }
    NVAccelerator::GpuUse use(_accel);
    if (!use)
        return false;
    if (!vidMem->getRmMemory()) {
        (void)vidMem->wire();
        if (!vidMem->getRmMemory() && _accel && !vidMem->isBar1CpuVisible()) {
            if (_accel->freeToPrepareMemory(vidMem)) {
                vidMem->complete();
            }
        }
    }
    if (!vidMem->getRmMemory()) {
        return !vidMem->isBar1CpuVisible();
    }
    if ((_nvResFlags & kNVResFlagBar1CpuVisible) == 0) {
        return true;
    }
    if (!shared) {
        return false;
    }
    task_t userTask = accelSharedTask(shared);
    if (!userTask || !vidMem->prepare()) {
        return false;
    }
    auto *desc = createBar1Descriptor(vidMem);
    if (!desc) {
        vidMem->complete();
        return false;
    }
    IOMemoryMap *map = desc->createMappingInTask(userTask, 0, kIOMapAnywhere | kIOMapWriteCombineCache);
    if (!map || map->getVirtualAddress() == 0) {
        OSSafeReleaseNULL(map);
        desc->release();
        vidMem->complete();
        return false;
    }
    releaseBar1UserMapping();
    setBar1Range(_bar1UserDesc, desc);
    if (!_bar1UserDesc) {
        map->release();
        vidMem->complete();
        return false;
    }
    vidMem->retain();
    _bar1PinnedVidMem = vidMem;
    accelResFlags1(this) &= static_cast<uint8_t>(~0x08U);
    _bar1UserMap = map;
    _bar1UserVa = static_cast<uint64_t>(map->getVirtualAddress());
    return true;
}

void NVResource::gatherPriorEvents(IOAccelEvent *outEv) const {
    if (!outEv || !_accel) {
        return;
    }
    NVEventMachine *em = _accel->getEventMachine();
    NVChannel *pagingCh = _accel->getPagingChannel();
    if (!em) {
        return;
    }
    em->initEvent(outEv);
    auto mergeSlot = [&](IOAccelEvent *slotEv) {
        if (!slotEv) {
            return;
        }
        if (pagingCh) {
            pagingCh->mergeEventExcluding(slotEv, outEv);
        } else {
            em->mergeEvent(slotEv, outEv);
        }
    };
    if ((accelResFlags0(this) & 0x10U) != 0) {
        mergeSlot(accelResSharedEvent(this));
    } else if (IOAccelMemoryMap *primaryMap = accelResPrimaryMap(this)) {
        if ((accelMemMapFlagsByte(primaryMap) & 0x04U) != 0) {
            mergeSlot(accelMemMapEvent(primaryMap));
        }
    }
    if ((accelResFlags1(this) & 0x10U) != 0) {
        if (uint8_t *altBase = accelResAltRo(this)) {
            mergeSlot(reinterpret_cast<IOAccelEvent *>(altBase + 0x00U));
            mergeSlot(reinterpret_cast<IOAccelEvent *>(altBase + 0x40U));
        }
    }
    if (uint8_t *roBase = accelResSharedRo(this)) {
        for (size_t slotOff = 0; slotOff <= 0xC0U; slotOff += 0x40U) {
            mergeSlot(reinterpret_cast<IOAccelEvent *>(roBase + slotOff));
        }
    }
}

void NVResource::recordPagingEventOnResource(const IOAccelEvent *ev) {
    if (!ev || !_accel) {
        return;
    }
    NVEventMachine *em = _accel->getEventMachine();
    if (!em) {
        return;
    }
    auto *srcEv = const_cast<IOAccelEvent *>(ev);
    if ((accelResFlags0(this) & 0x10U) != 0) {
        if (IOAccelEvent *sharedEv = accelResSharedEvent(this)) {
            em->mergeEvent(srcEv, sharedEv);
        }
    } else if (IOAccelMemoryMap *primaryMap = accelResPrimaryMap(this)) {
        em->mergeEvent(srcEv, accelMemMapEvent(primaryMap));
    }
    if ((accelResFlags1(this) & 0x10U) != 0) {
        if (uint8_t *altBase = accelResAltRo(this)) {
            em->mergeEvent(srcEv, reinterpret_cast<IOAccelEvent *>(altBase + 0x00U));
            em->mergeEvent(srcEv, reinterpret_cast<IOAccelEvent *>(altBase + 0x40U));
        }
    }
    if (uint8_t *roBase = accelResSharedRo(this)) {
        em->mergeEvent(srcEv, reinterpret_cast<IOAccelEvent *>(roBase + 0x00U));
        em->mergeEvent(srcEv, reinterpret_cast<IOAccelEvent *>(roBase + 0x40U));
        em->mergeEvent(srcEv, reinterpret_cast<IOAccelEvent *>(roBase + 0x80U));
        em->mergeEvent(srcEv, reinterpret_cast<IOAccelEvent *>(roBase + 0xC0U));
    }
}

bool NVResource::buildLinearShadowBlits(bool linearToTiled,
                                        bool singleSliceLevel,
                                        uint32_t slice,
                                        uint32_t level,
                                        uint32_t subX,
                                        uint32_t subY,
                                        uint32_t subW,
                                        uint32_t subH,
                                        uint32_t zDepth,
                                        NVPagingTexBlitDesc **outBlits,
                                        uint32_t *outCount) const {
    if (_linearShadowInfo == nullptr || outBlits == nullptr || outCount == nullptr) {
        return false;
    }
    *outBlits = nullptr;
    *outCount = 0;

    const NVTexLinearShadowInfo &info = *_linearShadowInfo;
    const bool is3D = (info.is3D != 0);
    const uint32_t bw = (info.blockWidth > 1U) ? static_cast<uint32_t>(info.blockWidth) : 1U;
    const uint32_t bh = (info.blockHeight > 1U) ? static_cast<uint32_t>(info.blockHeight) : 1U;
    const uint32_t startSlice = (singleSliceLevel && !is3D) ? slice : 0U;
    const uint32_t endSlice = (singleSliceLevel && !is3D) ? (slice + 1U) : static_cast<uint32_t>(info.arrayLen);
    const uint32_t startLevel = singleSliceLevel ? level : 0U;
    const uint32_t endLevel = singleSliceLevel ? (level + 1U) : static_cast<uint32_t>(info.mipLevels);
    if (startSlice >= info.arrayLen ||
        endSlice > info.arrayLen ||
        startLevel >= info.mipLevels ||
        endLevel > info.mipLevels) {
        return false;
    }

    uint32_t total = 0;
    for (uint32_t s = startSlice; s < endSlice; ++s) {
        for (uint32_t l = startLevel; l < endLevel; ++l) {
            const NVTexLinearLevelInfo &lv = info.levels[l];
            const uint32_t depthEl = (is3D && lv.depthEl > 0U) ? static_cast<uint32_t>(lv.depthEl) : 1U;
            if (is3D && singleSliceLevel) {
                const uint32_t zStart = (slice < depthEl) ? slice : depthEl;
                const uint32_t zCount = (zDepth > 0U && zStart + zDepth <= depthEl) ? zDepth : (depthEl - zStart);
                total += zCount;
            } else {
                total += depthEl;
            }
        }
    }
    if (total == 0 || total > 4096U) {
        return false;
    }

    auto *blits = static_cast<NVPagingTexBlitDesc *>(IOMallocZero(sizeof(NVPagingTexBlitDesc) * total));
    if (blits == nullptr) {
        return false;
    }

    const bool useSubRect = (singleSliceLevel && subW > 0 && subH > 0);
    uint32_t idx = 0;
    for (uint32_t s = startSlice; s < endSlice; ++s) {
        for (uint32_t l = startLevel; l < endLevel; ++l) {
            const NVTexLinearLevelInfo &lv = info.levels[l];
            const uint32_t fullWEl = static_cast<uint32_t>(lv.widthEl);
            const uint32_t fullHEl = static_cast<uint32_t>(lv.heightEl);
            if (fullWEl == 0 || fullHEl == 0) {
                continue;
            }
            uint32_t rx = 0;
            uint32_t ry = 0;
            uint32_t rw = fullWEl;
            uint32_t rh = fullHEl;
            if (useSubRect) {
                const uint32_t ex = subX / bw;
                const uint32_t ey = subY / bh;
                if (ex >= fullWEl || ey >= fullHEl) {
                    continue;
                }
                const uint32_t exEndRaw = (subX + subW + bw - 1U) / bw;
                const uint32_t eyEndRaw = (subY + subH + bh - 1U) / bh;
                const uint32_t exEnd = (exEndRaw <= fullWEl) ? exEndRaw : fullWEl;
                const uint32_t eyEnd = (eyEndRaw <= fullHEl) ? eyEndRaw : fullHEl;
                if (exEnd <= ex || eyEnd <= ey) {
                    continue;
                }
                rx = ex;
                ry = ey;
                rw = exEnd - ex;
                rh = eyEnd - ey;
            }
            const uint32_t depthEl = (is3D && lv.depthEl > 0U) ? static_cast<uint32_t>(lv.depthEl) : 1U;
            const uint32_t zStart = (is3D && singleSliceLevel) ? ((slice < depthEl) ? slice : depthEl) : 0U;
            const uint32_t zEnd =
                (is3D && singleSliceLevel && zDepth > 0U && zStart + zDepth <= depthEl) ? (zStart + zDepth) : depthEl;
            const uint64_t sliceLinStride =
                (lv.linearSliceStrideBytes > 0U)
                    ? static_cast<uint64_t>(lv.linearSliceStrideBytes)
                    : static_cast<uint64_t>(fullHEl) * static_cast<uint64_t>(lv.linearRowPitch);

            for (uint32_t z = zStart; z < zEnd && idx < total; ++z) {
                NVPagingTexBlitDesc &d = blits[idx++];
                d.linearOffsetBytes = static_cast<uint64_t>(s) * info.linearSliceStrideBytes +
                                      lv.linearOffsetBytes +
                                      (is3D ? (static_cast<uint64_t>(z) * sliceLinStride) : 0ULL) +
                                      static_cast<uint64_t>(ry) * lv.linearRowPitch +
                                      static_cast<uint64_t>(rx) * info.bpp;
                d.tiledOffsetBytes = static_cast<uint64_t>(s) * info.tiledArrayStrideBytes + lv.tiledOffsetBytes;
                d.linearRowPitch = lv.linearRowPitch;
                d.tiledRowPitch = lv.tiledRowStrideBytes;
                d.lineBytes = rw * info.bpp;
                d.heightEl = rh;
                d.tiledFullWidthBytes = lv.tiledRowStrideBytes;
                d.tiledFullHeightEl = fullHEl;
                d.tiledDepthEl = depthEl;
                d.tiledOriginXBytes = rx * info.bpp;
                d.tiledOriginYEl = ry;
                d.tiledLayer = is3D ? z : 0U;
                d.yLog2 = lv.yLog2;
                d.zLog2 = lv.zLog2;
                d.blackwellGobKind = lv.blackwellGobKind;
                d.linearToTiled = linearToTiled;
                d.pitchLinear = hasPitchLinearCache();
            }
        }
    }
    if (idx == 0) {
        IOFree(blits, sizeof(NVPagingTexBlitDesc) * total);
        return false;
    }
    *outBlits = blits;
    *outCount = idx;
    return true;
}

bool NVResource::buildDirtyTexRectBlitsFrom(bool linearToTiled,
                                            const NVDirtyTexRect *rects,
                                            uint32_t rectCount,
                                            NVPagingTexBlitDesc **outBlits,
                                            uint32_t *outCount) const {
    if (_linearShadowInfo == nullptr ||
        rects == nullptr ||
        rectCount == 0 ||
        outBlits == nullptr ||
        outCount == nullptr) {
        return false;
    }
    *outBlits = nullptr;
    *outCount = 0;

    const NVTexLinearShadowInfo &info = *_linearShadowInfo;
    const bool is3D = (info.is3D != 0);
    const uint32_t bw = (info.blockWidth > 1U) ? static_cast<uint32_t>(info.blockWidth) : 1U;
    const uint32_t bh = (info.blockHeight > 1U) ? static_cast<uint32_t>(info.blockHeight) : 1U;
    uint32_t validCount = 0;
    for (uint32_t i = 0; i < rectCount; ++i) {
        const NVDirtyTexRect &r = rects[i];
        if (r.level >= info.mipLevels || r.w == 0 || r.h == 0) {
            continue;
        }
        const NVTexLinearLevelInfo &lv = info.levels[r.level];
        const uint32_t depthEl = (is3D && lv.depthEl > 0U) ? static_cast<uint32_t>(lv.depthEl) : 1U;
        if (is3D ? (r.slice >= depthEl) : (r.slice >= info.arrayLen)) {
            continue;
        }
        if ((static_cast<uint32_t>(r.x) / bw) >= lv.widthEl || (static_cast<uint32_t>(r.y) / bh) >= lv.heightEl) {
            continue;
        }
        ++validCount;
    }
    if (validCount == 0) {
        return false;
    }

    auto *blits = static_cast<NVPagingTexBlitDesc *>(IOMallocZero(sizeof(NVPagingTexBlitDesc) * validCount));
    if (blits == nullptr) {
        return false;
    }

    uint32_t idx = 0;
    for (uint32_t i = 0; i < rectCount && idx < validCount; ++i) {
        const NVDirtyTexRect &r = rects[i];
        if (r.level >= info.mipLevels || r.w == 0 || r.h == 0) {
            continue;
        }
        const NVTexLinearLevelInfo &lv = info.levels[r.level];
        const uint32_t depthEl = (is3D && lv.depthEl > 0U) ? static_cast<uint32_t>(lv.depthEl) : 1U;
        if (is3D ? (r.slice >= depthEl) : (r.slice >= info.arrayLen)) {
            continue;
        }
        const uint32_t ex = static_cast<uint32_t>(r.x) / bw;
        const uint32_t ey = static_cast<uint32_t>(r.y) / bh;
        if (ex >= lv.widthEl || ey >= lv.heightEl) {
            continue;
        }
        const uint32_t exEndRaw = (static_cast<uint32_t>(r.x) + r.w + bw - 1U) / bw;
        const uint32_t eyEndRaw = (static_cast<uint32_t>(r.y) + r.h + bh - 1U) / bh;
        const uint32_t exEnd = (exEndRaw <= lv.widthEl) ? exEndRaw : lv.widthEl;
        const uint32_t eyEnd = (eyEndRaw <= lv.heightEl) ? eyEndRaw : lv.heightEl;
        if (exEnd <= ex || eyEnd <= ey) {
            continue;
        }
        const uint32_t rw = exEnd - ex;
        const uint32_t rh = eyEnd - ey;
        const uint64_t sliceLinStride =
            (lv.linearSliceStrideBytes > 0U)
                ? static_cast<uint64_t>(lv.linearSliceStrideBytes)
                : static_cast<uint64_t>(lv.heightEl) * static_cast<uint64_t>(lv.linearRowPitch);

        NVPagingTexBlitDesc &d = blits[idx++];
        d.linearOffsetBytes = (is3D ? (static_cast<uint64_t>(r.slice) * sliceLinStride)
                                    : (static_cast<uint64_t>(r.slice) * info.linearSliceStrideBytes)) +
                              lv.linearOffsetBytes +
                              static_cast<uint64_t>(ey) * lv.linearRowPitch +
                              static_cast<uint64_t>(ex) * info.bpp;
        d.tiledOffsetBytes =
            (is3D ? 0ULL : (static_cast<uint64_t>(r.slice) * info.tiledArrayStrideBytes)) + lv.tiledOffsetBytes;
        d.linearRowPitch = lv.linearRowPitch;
        d.tiledRowPitch = lv.tiledRowStrideBytes;
        d.lineBytes = rw * info.bpp;
        d.heightEl = rh;
        d.tiledFullWidthBytes = lv.tiledRowStrideBytes;
        d.tiledFullHeightEl = static_cast<uint32_t>(lv.heightEl);
        d.tiledDepthEl = depthEl;
        d.tiledOriginXBytes = ex * info.bpp;
        d.tiledOriginYEl = ey;
        d.tiledLayer = is3D ? static_cast<uint32_t>(r.slice) : 0U;
        d.yLog2 = lv.yLog2;
        d.zLog2 = lv.zLog2;
        d.blackwellGobKind = lv.blackwellGobKind;
        d.linearToTiled = linearToTiled;
        d.pitchLinear = hasPitchLinearCache();
    }
    if (idx == 0) {
        IOFree(blits, sizeof(NVPagingTexBlitDesc) * validCount);
        return false;
    }
    *outBlits = blits;
    *outCount = idx;
    return true;
}

void NVResource::markClientSharedSysDirty() {
    uint8_t *rw = accelResSharedRw(this);
    if (!rw) {
        return;
    }
    auto *sysValid = reinterpret_cast<uint16_t *>(rw + 0x00U);
    auto *vidValid = reinterpret_cast<uint16_t *>(rw + 0x0CU);
    sysValid[0] |= 1U;
    vidValid[0] &= static_cast<uint16_t>(~1U);
    rw[0x1CU] |= 0x01U;
}

void NVResource::clearDirtyTracking() {
    NVScopedLock dirtyGuard(_dirtyLock);
    clearDirtyStateLocked();
}

void NVResource::markFullPageonRequired() {
    NVScopedLock dirtyGuard(_dirtyLock);
    clearDirtyStateLocked();
    _fullPageonRequired = true;
}

void NVResource::dirtyFaceLevels(unsigned int face, unsigned int levelMask) {
    super::dirtyFaceLevels(face, levelMask);
    NVScopedLock dirtyGuard(_dirtyLock);
    ++_dirtyGeneration;
    _dirtyFull = true;
}

void NVResource::dirtyBufferRange(unsigned int offset, unsigned int length) {
    dirtyBufferRange(static_cast<unsigned long long>(offset), static_cast<unsigned long long>(length));
}

void NVResource::dirtyBufferRange(unsigned long long offset, unsigned long long length) {
    if (length == 0 || (_nvResFlags & kNVResFlagBar1CpuVisible)) {
        return;
    }
    if (!_linearShadowInfo &&
        !__atomic_load_n(&_migrationActive, __ATOMIC_ACQUIRE) &&
        accelResMemory(this) &&
        isGpuBackedBySysmem()) {
        return;
    }
    const uint64_t start = static_cast<uint64_t>(offset);
    const uint64_t end =
        (static_cast<uint64_t>(length) > UINT64_MAX - start) ? UINT64_MAX : (start + static_cast<uint64_t>(length));

    {
        NVScopedLock dirtyGuard(_dirtyLock);
        ++_dirtyGeneration;
        if (!_dirtyFull && !_dirtyCoverageLost) {
            // One managed constant buffer publishes a single interval. Heap siblings keep disjoint ranges.
            const bool singleSpan = _nvResFlags == kNVResFlagManagedConstants;
            uint32_t first = 0;
            while (!singleSpan && first < _dirtyRangeCount && _dirtyRanges[first].end < start) {
                ++first;
            }
            NVDirtyRange merged {start, end};
            uint32_t next = first;
            while (next < _dirtyRangeCount && (singleSpan || _dirtyRanges[next].start <= merged.end)) {
                const auto &range = _dirtyRanges[next++];
                if (range.start < merged.start) {
                    merged.start = range.start;
                }
                if (range.end > merged.end) {
                    merged.end = range.end;
                }
            }
            const uint32_t count = first + 1U + (_dirtyRangeCount - next);
            if (_dirtyRanges.reserve(count, _dirtyRangeCount)) {
                auto *ranges = _dirtyRanges.data();
                memmove(ranges + first + 1U, ranges + next, sizeof(*ranges) * (_dirtyRangeCount - next));
                ranges[first] = merged;
                _dirtyRangeCount = count;
            } else {
                _dirtyCoverageLost = true;
            }
        }
    }
    markClientSharedSysDirty();
}

void NVResource::dirtyVendorCommand(unsigned int opcode, unsigned long long payload) {
    if ((opcode & 0xF0000000U) != kNVDirtyVendorTexRectBase || !_linearShadowInfo) {
        return;
    }
    const uint32_t rawSlice = static_cast<uint32_t>(opcode & 0xFFFFU);
    const uint32_t rawLevel = static_cast<uint32_t>((opcode >> 16) & 0xFFU);
    const uint32_t rawX = static_cast<uint32_t>(payload & 0xFFFFULL);
    const uint32_t rawY = static_cast<uint32_t>((payload >> 16) & 0xFFFFULL);
    const uint32_t rawW = static_cast<uint32_t>((payload >> 32) & 0xFFFFULL);
    const uint32_t rawH = static_cast<uint32_t>((payload >> 48) & 0xFFFFULL);
    if (rawLevel >= _linearShadowInfo->mipLevels || rawW == 0 || rawH == 0) {
        return;
    }
    const uint32_t maxSlice = (_linearShadowInfo->is3D != 0)
                                  ? ((_linearShadowInfo->levels[rawLevel].depthEl > 0U)
                                         ? static_cast<uint32_t>(_linearShadowInfo->levels[rawLevel].depthEl)
                                         : 1U)
                                  : static_cast<uint32_t>(_linearShadowInfo->arrayLen);
    if (rawSlice >= maxSlice) {
        return;
    }
    const bool rectOverflowsU16 = (rawSlice > UINT16_MAX) ||
                                  (rawLevel > UINT16_MAX) ||
                                  (rawX > UINT16_MAX) ||
                                  (rawY > UINT16_MAX) ||
                                  (rawW > UINT16_MAX) ||
                                  (rawH > UINT16_MAX) ||
                                  ((rawX + rawW) > UINT16_MAX) ||
                                  ((rawY + rawH) > UINT16_MAX);
    {
        NVScopedLock dirtyGuard(_dirtyLock);
        ++_dirtyGeneration;
        if (rectOverflowsU16) {
            _dirtyCoverageLost = true;
        } else if (!_dirtyFull && !_dirtyCoverageLost) {
            NVDirtyTexRect edit {static_cast<uint16_t>(rawSlice),
                                 static_cast<uint16_t>(rawLevel),
                                 static_cast<uint16_t>(rawX),
                                 static_cast<uint16_t>(rawY),
                                 static_cast<uint16_t>(rawW),
                                 static_cast<uint16_t>(rawH)};
            bool merged = false;
            for (uint32_t i = 0; i < _dirtyTexRectCount; ++i) {
                auto &r = _dirtyTexRects[i];
                if (r.slice != edit.slice || r.level != edit.level) {
                    continue;
                }
                const uint32_t right = r.x + r.w;
                const uint32_t bottom = r.y + r.h;
                // A bounding box may include pixels whose only current copy is on the GPU.
                if (rawX >= r.x && rawY >= r.y && rawX + rawW <= right && rawY + rawH <= bottom) {
                    merged = true;
                } else if (rawX <= r.x && rawY <= r.y && rawX + rawW >= right && rawY + rawH >= bottom) {
                    r = edit;
                    merged = true;
                } else if (rawY == r.y && rawH == r.h && rawX <= right && rawX + rawW >= r.x) {
                    r.x = rawX < r.x ? edit.x : r.x;
                    r.w = static_cast<uint16_t>((rawX + rawW > right ? rawX + rawW : right) - r.x);
                    merged = true;
                } else if (rawX == r.x && rawW == r.w && rawY <= bottom && rawY + rawH >= r.y) {
                    r.y = rawY < r.y ? edit.y : r.y;
                    r.h = static_cast<uint16_t>((rawY + rawH > bottom ? rawY + rawH : bottom) - r.y);
                    merged = true;
                }
                if (merged) {
                    break;
                }
            }
            if (!merged) {
                if (_dirtyTexRects.reserve(_dirtyTexRectCount + 1U, _dirtyTexRectCount)) {
                    _dirtyTexRects[_dirtyTexRectCount++] = edit;
                } else {
                    _dirtyCoverageLost = true;
                }
            }
        }
    }
    markClientSharedSysDirty();
}

void NVResource::markGpuVidWrite() {
    if ((accelResType(this) & 0x40U) == 0 || _fallenBackToSysMem) {
        return;
    }
    uint8_t *rw = accelResSharedRw(this);
    if (!rw) {
        return;
    }
    uint32_t faces = accelResNumFaces(this);
    if (faces == 0 || faces > 6U) {
        faces = 1U;
    }
    auto *sysValid = reinterpret_cast<uint16_t *>(rw + 0x00U);
    auto *vidValid = reinterpret_cast<uint16_t *>(rw + 0x0CU);
    for (uint32_t f = 0; f < faces; ++f) {
        vidValid[f] |= 0xFFFFU;
        sysValid[f] = 0U;
    }
    NVScopedLock guard(_dirtyLock);
    _fullPageonRequired = false;
}

void NVResource::zeroVidMemory(IOAccelEvent *ev, unsigned long long ktraceId) {
    (void)ktraceId;
    if (!_accel || (_nvResFlags & kNVResFlagBar1CpuVisible) != 0) {
        return;
    }
    auto *vidMem = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (!vidMem) {
        return;
    }
    _zeroFailed = false;
    {
        NVScopedLock guard(vidMem->_mapLock);
        if (vidMem->_subAllocZeroed) {
            vidMem->_subAllocZeroed = false;
            return;
        }
    }
    NVRMMemoryHandle *rmMem = vidMem->retainRmMemory();
    const uint64_t len = vidMem->getLength();
    if (!rmMem || len == 0) {
        _zeroFailed = true;
        if (rmMem) {
            nvrm_kpi_release_memory(_accel->getRmAdapter(), rmMem);
        }
        return;
    }
    bool skipZero = false;
    {
        IOAccelSysMemory *sysMem = accelResSysMemory(this);
        NVScopedLock dirtyGuard(_dirtyLock);
        if (!_fullPageonRequired && !_multiPlaneInfo) {
            if (!_linearShadowInfo) {
                if (sysMem != nullptr &&
                    sysMem->getLength() >= len &&
                    (_dirtyFull ||
                     (_dirtyRangeCount == 1U && _dirtyRanges[0].start == 0 && _dirtyRanges[0].end >= len))) {
                    skipZero = true;
                }
            } else {
                const uint32_t bw = (_linearShadowInfo->blockWidth > 1U) ? _linearShadowInfo->blockWidth : 1U;
                const uint32_t bh = (_linearShadowInfo->blockHeight > 1U) ? _linearShadowInfo->blockHeight : 1U;
                if (_dirtyFull ||
                    (_linearShadowInfo->is3D == 0 &&
                     _linearShadowInfo->arrayLen == 1U &&
                     _linearShadowInfo->mipLevels == 1U &&
                     _dirtyTexRectCount == 1U &&
                     _dirtyTexRects[0].slice == 0U &&
                     _dirtyTexRects[0].level == 0U &&
                     _dirtyTexRects[0].x == 0U &&
                     _dirtyTexRects[0].y == 0U &&
                     _dirtyTexRects[0].w >= static_cast<uint32_t>(_linearShadowInfo->levels[0].widthEl) * bw &&
                     _dirtyTexRects[0].h >= static_cast<uint32_t>(_linearShadowInfo->levels[0].heightEl) * bh)) {
                    skipZero = true;
                }
            }
        }
    }
    if (skipZero) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), rmMem);
        return;
    }
    IOAccelEvent waitEv {};
    gatherPriorEvents(&waitEv);
    _zeroFailed = !_accel->submitPagingZero(vidMem, rmMem, len, &waitEv, ev) || (ev && ev->entries[0].stampIndex < 0);
    if (!_zeroFailed) {
        if (ev) {
            recordPagingEventOnResource(ev);
        }
    }
    nvrm_kpi_release_memory(_accel->getRmAdapter(), rmMem);
}

static bool waitForPagingCopy(NVAccelerator *accel, const IOAccelEventEntry &stamp) {
    auto *paging = accel->getPagingChannel();
    return paging &&
           stamp.stampIndex >= 0 &&
           paging->getStampIndex() == stamp.stampIndex &&
           paging->waitForStampValue(stamp.targetStamp) == kIOReturnSuccess;
}

bool NVResource::videoOutputFailed() {
    if (_videoFailed && _videoSeed != surfaceUnlockSeed(accelDevCacheSurface(this)))
        _videoFailed = false;
    return _videoFailed;
}

bool NVResource::canReadVideoOutput() {
    return !videoOutputFailed() && (!_multiPlaneInfo || !_multiPlaneInfo->lostPlanes || reconcilePlanes());
}

bool NVResource::reconcilePlanes(uint32_t mask) {
    if (!_multiPlaneInfo)
        return true;
    auto &info = *_multiPlaneInfo;
    const auto generation = _accel->_vramLossGeneration;
    if (!mask && generation == info.vramGeneration)
        return true;
    auto *rw = accelResSharedRw(this);
    if (!rw)
        return false;
    const bool lost = info.vramGeneration != generation && !isGpuBackedBySysmem();
    uint32_t failed = 0;
    // IOAccel can publish sysValid before COPY completes. Check each plane before using that bit.
    for (unsigned i = 0; i < info.planeCount; ++i) {
        const auto bit = 1U << i;
        auto &stamp = info.planes[i].readback;
        if (stamp.stampIndex < 0 || (!lost && !(mask & bit)))
            continue;
        if (!waitForPagingCopy(_accel, stamp)) {
            failed |= bit;
            if ((rw[0] & bit) && !(rw[0x0c] & bit))
                info.lostPlanes |= bit;
            rw[0] &= static_cast<uint8_t>(~bit);
        }
        stamp.stampIndex = -1;
    }
    info.vramGeneration = generation;
    if (lost) {
        info.lostPlanes |= pendingPlanes(false);
        rw[0x0c] &= static_cast<uint8_t>(~info.allPlanes);
        rw[0x1c] |= 1U;
        accelResFlags1(this) |= 0x08U;
        markFullPageonRequired();
    }
    info.lostPlanes &= ~(rw[0] & mask);
    return !((failed | info.lostPlanes) & mask);
}

uint32_t NVResource::pendingPlanes(bool toVid) const {
    // IOSurface wrappers use their plane index as a level bit on face zero.
    const auto *rw = accelResSharedRw(this);
    if (!rw)
        return 0;
    const uint32_t sys = rw[0], vid = rw[0x0c];
    return (toVid ? sys & ~vid : vid & ~sys) & NVMultiPlaneIOSurfaceInfo::allPlanes;
}

bool NVResource::copyPlanes(uint32_t mask,
                            bool toVid,
                            IOAccelMemory *gpu,
                            NVRMMemoryHandle *rm,
                            const IOAccelEvent *wait,
                            IOAccelEvent *event,
                            NVBlockFence *fence) {
    auto *sys = accelResSysMemory(this);
    NVPagingLinearCopyRange ranges[NVMultiPlaneIOSurfaceInfo::planeCount];
    uint32_t count = 0;
    for (unsigned i = 0; i < _multiPlaneInfo->planeCount; ++i) {
        if (!(mask & (1U << i)))
            continue;
        const auto &plane = _multiPlaneInfo->planes[i];
        const auto offset = _multiPlaneInfo->base + plane.offset;
        ranges[count++] = NVPagingLinearCopyRange {offset, offset, plane.visibleBytes};
    }
    if (!sys || !rm || !count)
        return false;
    if (toVid)
        return _accel->submitPagingCopyLinearMulti(sys, nullptr, gpu, rm, ranges, count, wait, event, fence);
    if (!event ||
        !_accel->submitPagingCopyLinearMulti(gpu, rm, sys, nullptr, ranges, count, wait, event, fence) ||
        event->entries[0].stampIndex < 0)
        return false;
    for (unsigned i = 0; i < _multiPlaneInfo->planeCount; ++i) {
        if (mask & (1U << i))
            _multiPlaneInfo->planes[i].readback = event->entries[0];
    }
    return true;
}

void NVResource::pageoff(IOAccelEvent *ev, bool inLinear, bool *outLinear, unsigned long long ktraceId) {
    (void)inLinear;
    (void)ktraceId;
    if (outLinear) {
        *outLinear = false;
    }
    if (_nvResFlags & kNVResFlagBar1CpuVisible) {
        _pageoffFailed = false;
        return;
    }
    _pageoffFailed = true;
    if (!_accel ||
        _pageonFailed ||
        _zeroFailed ||
        videoOutputFailed() ||
        (_multiPlaneInfo && !reconcilePlanes(_multiPlaneInfo->pageoffMask))) {
        return;
    }
    IOAccelMemory *gpuMem = accelResMemory(this);
    IOAccelSysMemory *sysMem = accelResSysMemory(this);
    if (!gpuMem || !sysMem || gpuMem == sysMem) {
        _pageoffFailed = !gpuMem || !sysMem;
        return;
    }
    auto *vidMem = OSDynamicCast(NVVidMemory, gpuMem);
    NVRMMemoryHandle *vidRm = vidMem ? vidMem->retainRmMemory() : nullptr;
    if (vidMem && !vidRm) {
        return;
    }

    IOAccelEvent waitEv {};
    gatherPriorEvents(&waitEv);

    bool ok = false;
    if (_multiPlaneInfo) {
        ok = copyPlanes(pendingPlanes(false) & _multiPlaneInfo->pageoffMask, false, gpuMem, vidRm, &waitEv, ev);
    } else if (_linearShadowInfo) {
        NVPagingTexBlitDesc *blits = nullptr;
        uint32_t blitCount = 0;
        if (buildLinearShadowBlits(false, false, 0, 0, 0, 0, 0, 0, 0, &blits, &blitCount)) {
            ok = _accel->submitPagingCopyTexture(sysMem, gpuMem, vidRm, blits, blitCount, false, &waitEv, ev);
            IOFree(blits, sizeof(NVPagingTexBlitDesc) * blitCount);
        }
    } else {
        const uint64_t gpuLen = gpuMem->getLength();
        const uint64_t sysLen = sysMem->getLength();
        const uint64_t copyLen = (gpuLen < sysLen) ? gpuLen : sysLen;
        if (copyLen > 0) {
            // CE reads CBC-compressed vidmem through L2/LTC (hardware decompresses into uncompressed sysmem).
            ok = _accel->submitPagingCopyLinear(gpuMem, vidRm, 0, sysMem, nullptr, 0, copyLen, &waitEv, ev);
        }
    }
    _pageoffFailed = !ok || (ev && ev->entries[0].stampIndex < 0);
    if (!_pageoffFailed && outLinear) {
        *outLinear = _linearShadowInfo || _multiPlaneInfo;
    }
    if (!_pageoffFailed && ev) {
        recordPagingEventOnResource(ev);
    }
    if (vidRm) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), vidRm);
    }
}

void NVResource::pageoff(IOAccelEvent *ev, bool inLinear, bool *outLinear) { pageoff(ev, inLinear, outLinear, 0ULL); }

__attribute__((noinline)) bool NVResource::snapshotAndBuildPageonTexBlits(NVPagingTexBlitDesc **outBlits,
                                                                          uint32_t *outCount) {
    NVDirtyStorage<NVDirtyTexRect> snapRects;
    uint32_t snapRectCount = 0;
    bool snapDirtyFull = false;
    bool snapFullReq = false;
    {
        NVScopedLock dirtyGuard(_dirtyLock);
        if (_dirtyCoverageLost || !snapRects.reserve(_dirtyTexRectCount)) {
            return false;
        }
        snapRectCount = _dirtyTexRectCount;
        for (uint32_t i = 0; i < snapRectCount; ++i) {
            snapRects[i] = _dirtyTexRects[i];
        }
        snapDirtyFull = _dirtyFull;
        snapFullReq = _fullPageonRequired;
    }
    const bool useSparse = !snapFullReq && !snapDirtyFull && snapRectCount > 0;
    return useSparse ? buildDirtyTexRectBlitsFrom(true, snapRects.data(), snapRectCount, outBlits, outCount)
                     : buildLinearShadowBlits(true, false, 0, 0, 0, 0, 0, 0, 0, outBlits, outCount);
}

__attribute__((noinline)) bool NVResource::pageonSparseLinear(IOAccelSysMemory *sysMem,
                                                              IOAccelMemory *gpuMem,
                                                              NVRMMemoryHandle *vidRm,
                                                              uint64_t maxLen,
                                                              const IOAccelEvent *waitEv,
                                                              IOAccelEvent *ev) {
    NVDirtyStorage<NVPagingLinearCopyRange> copyRanges;
    uint32_t copyCount = 0;
    bool doFull = false;
    {
        NVScopedLock dirtyGuard(_dirtyLock);
        if (_dirtyCoverageLost || !copyRanges.reserve(_dirtyRangeCount)) {
            return false;
        }
        if (_fullPageonRequired || _dirtyFull || _dirtyRangeCount == 0) {
            doFull = true;
        } else {
            for (uint32_t i = 0; i < _dirtyRangeCount; ++i) {
                const uint64_t s = _dirtyRanges[i].start;
                if (s >= maxLen) {
                    continue;
                }
                const uint64_t e = (_dirtyRanges[i].end > maxLen) ? maxLen : _dirtyRanges[i].end;
                if (e > s) {
                    NVPagingLinearCopyRange &dst = copyRanges[copyCount++];
                    dst.srcOff = s;
                    dst.dstOff = s;
                    dst.length = e - s;
                }
            }
        }
    }
    if (doFull) {
        return _accel->submitPagingCopyLinear(sysMem, nullptr, 0, gpuMem, vidRm, 0, maxLen, waitEv, ev);
    }
    if (copyCount == 0) {
        return false;
    }
    return _accel->submitPagingCopyLinearMulti(
        sysMem, nullptr, gpuMem, vidRm, copyRanges.data(), copyCount, waitEv, ev);
}

void NVResource::pageon(IOAccelEvent *ev, bool fromLinear, unsigned long long ktraceId) {
    (void)fromLinear;
    (void)ktraceId;
    if (_nvResFlags & kNVResFlagBar1CpuVisible) {
        clearDirtyTracking();
        _pageonFailed = false;
        return;
    }
    _pageonFailed = true;
    if (!_accel || _zeroFailed || videoOutputFailed() || !reconcilePlanes()) {
        return;
    }
    IOAccelMemory *gpuMem = accelResMemory(this);
    IOAccelSysMemory *sysMem = accelResSysMemory(this);
    if (!gpuMem || !sysMem) {
        return;
    }
    if (gpuMem == sysMem) {
        clearDirtyTracking();
        _pageonFailed = false;
        return;
    }
    auto *vidMem = OSDynamicCast(NVVidMemory, gpuMem);
    NVRMMemoryHandle *vidRm = vidMem ? vidMem->retainRmMemory() : nullptr;
    if (vidMem && !vidRm) {
        return;
    }

    IOAccelEvent waitEv {};
    gatherPriorEvents(&waitEv);

    uint64_t generation;
    {
        NVScopedLock guard(_dirtyLock);
        generation = _dirtyGeneration;
    }
    bool ok = false;
    if (_multiPlaneInfo) {
        const auto mask = pendingPlanes(true);
        ok = copyPlanes(mask, true, gpuMem, vidRm, &waitEv, ev);
    } else if (_linearShadowInfo) {
        NVPagingTexBlitDesc *blits = nullptr;
        uint32_t blitCount = 0;
        if (snapshotAndBuildPageonTexBlits(&blits, &blitCount)) {
            ok = _accel->submitPagingCopyTexture(sysMem, gpuMem, vidRm, blits, blitCount, true, &waitEv, ev);
            IOFree(blits, sizeof(NVPagingTexBlitDesc) * blitCount);
        }
    } else {
        const uint64_t gpuLen = gpuMem->getLength();
        const uint64_t sysLen = sysMem->getLength();
        const uint64_t maxLen = (gpuLen < sysLen) ? gpuLen : sysLen;
        if (maxLen > 0) {
            ok = pageonSparseLinear(sysMem, gpuMem, vidRm, maxLen, &waitEv, ev);
        }
    }
    if (ok && (!ev || ev->entries[0].stampIndex >= 0)) {
        if (ev) {
            recordPagingEventOnResource(ev);
        }
        // A failed enqueue or a racing CPU write must retry exactly the dirty regions.
        NVScopedLock guard(_dirtyLock);
        if (generation == _dirtyGeneration) {
            clearDirtyStateLocked();
            _pageonFailed = false;
            accelResDirtyStart(this) = 0;
            accelResDirtyEnd(this) = 0;
        }
    }
    if (vidRm) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), vidRm);
    }
}

void NVResource::pageon(IOAccelEvent *ev, bool fromLinear) { pageon(ev, fromLinear, 0ULL); }

void NVResource::pageonIfNeeded() {
    if (videoOutputFailed())
        return;
    if (!reconcilePlanes()) {
        // Lost planes already block readers. Only latch a skipped upload for a transient readback failure.
        if (!_multiPlaneInfo->lostPlanes && pendingPlanes(true))
            _pageonFailed = true;
        return;
    }
    uint8_t *rw = accelResSharedRw(this);
    uint16_t video[6] {};
    if (rw) {
        memcpy(video, rw + 0x0C, sizeof(video));
    }
    super::pageonIfNeeded();
    // IOAccel promotes validity unconditionally after the void vendor callback.
    if (_pageonFailed && rw) {
        memcpy(rw + 0x0C, video, sizeof(video));
        rw[0x1C] |= 1U;
    }
}

void NVResource::pageoffIfNeeded(unsigned int faces, unsigned int levels) {
    const uint32_t mask = (faces & 1U) ? levels & NVMultiPlaneIOSurfaceInfo::allPlanes : 0U;
    if (!reconcilePlanes(mask) || videoOutputFailed()) {
        _pageoffFailed = true;
        return;
    }
    uint8_t *rw = accelResSharedRw(this);
    uint16_t system[6] {};
    if (rw) {
        memcpy(system, rw, sizeof(system));
    }
    const uint8_t layout = accelField<uint8_t>(this, 0x0C) & 0x80U;
    _pageoffFailed = false;
    if (_multiPlaneInfo)
        _multiPlaneInfo->pageoffMask = mask;
    super::pageoffIfNeeded(faces, _multiPlaneInfo ? mask : levels);
    if (_multiPlaneInfo) {
        _multiPlaneInfo->pageoffMask = _multiPlaneInfo->allPlanes;
        if (!reconcilePlanes(mask))
            _pageoffFailed = true;
        // The family merges every video level after the callback, even for a partial readback.
        if (rw)
            rw[0] &= static_cast<uint8_t>(system[0] | mask | ~_multiPlaneInfo->allPlanes);
    }
    if (_pageoffFailed) {
        // The pageoff output encodes the backing layout, not transfer success.
        auto &flags = accelField<uint8_t>(this, 0x0C);
        flags = (flags & 0x7FU) | layout;
        if (rw) {
            memcpy(rw, system, sizeof(system));
        }
    }
}

bool NVResource::prepareForEviction() {
    // A live BAR1 CPU mapping pins the same VRAM until releaseBar1UserMapping().
    if ((_nvResFlags & kNVResFlagBar1CpuVisible) ||
        _pageonFailed ||
        _zeroFailed ||
        !reconcilePlanes() ||
        videoOutputFailed()) {
        return false;
    }
    {
        NVScopedLock guard(_dirtyLock);
        if (_multiPlaneInfo && _externalPins)
            return false;
        // A full readback would overwrite pending CPU edits in the shadow.
        if (_dirtyRangeCount || _dirtyTexRectCount || _dirtyFull || _dirtyCoverageLost) {
            return false;
        }
    }
    super::unload();
    return !_pageoffFailed && reconcilePlanes();
}

void NVResource::unload() {
    if (!prepareForEviction()) {
        return;
    }
    markFullPageonRequired();
    accelResDirtyStart(this) = 0;
    accelResDirtyEnd(this) = 0;
}

__attribute__((noinline)) bool NVResource::fallbackCopyLinearFromVram(NVVidMemory *vidMem,
                                                                      NVRMMemoryHandle *vidRm,
                                                                      IOAccelSysMemory *fbSys,
                                                                      uint64_t copyLen,
                                                                      const IOAccelEvent *waitEv,
                                                                      IOAccelEvent *copyEv) {
    // Copy only clean complement intervals from VRAM so pending CPU dirty ranges survive.
    NVDirtyStorage<NVPagingLinearCopyRange, 17U> cleanRanges;
    uint32_t cleanCount = 0;
    bool skipFullCopy = false;
    bool copyFull = false;
    {
        NVScopedLock dirtyGuard(_dirtyLock);
        if (_dirtyCoverageLost || !cleanRanges.reserve(_dirtyRangeCount + 1U)) {
            return false;
        }
        if (_dirtyFull || _fullPageonRequired) {
            skipFullCopy = true;
        } else if (_dirtyRangeCount == 0) {
            copyFull = true;
        } else {
            uint64_t cursor = 0;
            for (uint32_t i = 0; i < _dirtyRangeCount && cursor < copyLen; ++i) {
                const uint64_t ds = (_dirtyRanges[i].start < copyLen) ? _dirtyRanges[i].start : copyLen;
                const uint64_t de = (_dirtyRanges[i].end < copyLen) ? _dirtyRanges[i].end : copyLen;
                if (ds > cursor) {
                    NVPagingLinearCopyRange &dst = cleanRanges[cleanCount++];
                    dst.srcOff = cursor;
                    dst.dstOff = cursor;
                    dst.length = ds - cursor;
                }
                if (de > cursor) {
                    cursor = de;
                }
            }
            if (cursor < copyLen) {
                NVPagingLinearCopyRange &dst = cleanRanges[cleanCount++];
                dst.srcOff = cursor;
                dst.dstOff = cursor;
                dst.length = copyLen - cursor;
            }
        }
    }
    if (skipFullCopy) {
        return true;
    }
    bool copyOk = true;
    if (copyFull) {
        copyOk = _accel->submitPagingCopyLinear(vidMem, vidRm, 0, fbSys, nullptr, 0, copyLen, waitEv, copyEv);
    } else if (cleanCount > 0) {
        copyOk = _accel->submitPagingCopyLinearMulti(
            vidMem, vidRm, fbSys, nullptr, cleanRanges.data(), cleanCount, waitEv, copyEv);
    } else {
        return true;
    }
    if (!copyOk || copyEv->entries[0].stampIndex < 0) {
        return false;
    }
    recordPagingEventOnResource(copyEv);
    return true;
}

class NVMappingSnapshot {
public:
    NVMappingSnapshot() = default;
    NVMappingSnapshot(const NVMappingSnapshot &) = delete;
    NVMappingSnapshot &operator=(const NVMappingSnapshot &) = delete;
    ~NVMappingSnapshot() {
        OSSafeReleaseNULL(_members);
        OSSafeReleaseNULL(_destination);
        OSSafeReleaseNULL(_source);
        if (_active) {
            __atomic_clear(_active, __ATOMIC_RELEASE);
        }
    }

    bool acquire(bool &active) {
        if (_active || __atomic_test_and_set(&active, __ATOMIC_ACQUIRE)) {
            return false;
        }
        _active = &active;
        return true;
    }

    bool check(IOAccelMemory *source, IOAccelMemory *destination, int count, int used, bool publish) {
        if (publish) {
            if (_source != source ||
                _destination != destination ||
                count != _sourceCount ||
                used != _destinationCount) {
                return false;
            }
        } else {
            if (_source || _members) {
                return false;
            }
            if (count + used) {
                _members = OSArray::withCapacity(count + used);
                if (!_members) {
                    return false;
                }
            }
        }

        auto **from = accelField<IOAccelMemoryMap **>(source, 0x50);
        auto **to = accelField<IOAccelMemoryMap **>(destination, 0x50);
        if ((count && !from) || (used && !to)) {
            return false;
        }
        for (int i = 0; i < count + used; ++i) {
            auto *map = i < count ? from[i] : to[i - count];
            if (!map || (publish ? _members->getObject(i) != map : !_members->setObject(map))) {
                return false;
            }
        }
        if (!publish) {
            source->retain();
            destination->retain();
            _source = source;
            _destination = destination;
            _sourceCount = count;
            _destinationCount = used;
        }
        return true;
    }

private:
    bool *_active = nullptr;
    IOAccelMemory *_source = nullptr;
    IOAccelMemory *_destination = nullptr;
    OSArray *_members = nullptr;
    int _sourceCount = 0;
    int _destinationCount = 0;
};

bool NVResource::fallback() {
    if ((_nvResFlags & kNVResFlagBar1CpuVisible) || !reconcilePlanes() || videoOutputFailed()) {
        return false;
    }
    NVMappingSnapshot snapshot;
    {
        NVScopedLock guard(_dirtyLock);
        if (_dirtyCoverageLost) {
            return false;
        }
    }
    if (!snapshot.acquire(_migrationActive)) {
        return false;
    }
    auto *vidMem = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (!vidMem) {
        return false;
    }

    IOAccelSysMemory *fbSys = nullptr;
    if (!_linearShadowInfo) {
        IOAccelSysMemory *existingSys = accelResSysMemory(this);
        if (!existingSys) {
            (void)allocBackingMemory();
            existingSys = accelResSysMemory(this);
        }
        if (existingSys) {
            existingSys->retain();
            fbSys = existingSys;
        }
    } else {
        // Linear-shadow textures keep +0x80 linear for CPU and allocate a block-linear fallback for GPU.
        fbSys = super::allocFallbackMemory();
    }
    if (!fbSys) {
        return false;
    }

    if (!_accel || !_accel->redirectIdleMappings(vidMem, fbSys, false, snapshot)) {
        fbSys->release();
        return false;
    }
    vidMem->finishAllEvent();
    if (accelResMemory(this) != vidMem) {
        fbSys->release();
        return false;
    }

    auto *em = _accel->getEventMachine();
    if (!em || _zeroFailed || _pageonFailed) {
        fbSys->release();
        return false;
    }
    uint64_t generation;
    {
        NVScopedLock guard(_dirtyLock);
        generation = _dirtyGeneration;
    }
    NVRMMemoryHandle *vidRm = vidMem->retainRmMemory();
    bool copyOk = true;
    bool needUnwireVidMem = false;
    bool copiedFromLinearShadow = false;
    IOAccelEvent waitEv {};
    alignas(8) IOAccelEvent copyEv {};
    em->initEvent(&copyEv);
    if (vidRm) {
        needUnwireVidMem = true;
        const uint64_t vidLen = vidMem->getLength();
        const uint64_t fbLen = fbSys->getLength();
        const uint64_t copyLen = (vidLen < fbLen) ? vidLen : fbLen;
        copyOk = copyLen > 0;
        if (copyOk) {
            // Respect sysValid/vidValid and pending CPU dirty ranges so stale VRAM never clobbers CPU writes.
            bool hasValidVid = true;
            if (_multiPlaneInfo) {
                hasValidVid = pendingPlanes(false) != 0;
            } else if (!_linearShadowInfo) {
                if (const uint8_t *rw = accelResSharedRw(this)) {
                    const uint16_t sysV = *reinterpret_cast<const uint16_t *>(rw + 0x00U);
                    const uint16_t vidV = *reinterpret_cast<const uint16_t *>(rw + 0x0CU);
                    if (vidV == 0 && sysV != 0) {
                        NVScopedLock dirtyGuard(_dirtyLock);
                        if (_dirtyRangeCount == 0 || _dirtyFull || _fullPageonRequired) {
                            hasValidVid = false;
                        }
                    }
                }
            }

            if (hasValidVid) {
                gatherPriorEvents(&waitEv);
                if (_multiPlaneInfo) {
                    copyOk = copyPlanes(pendingPlanes(false), false, vidMem, vidRm, &waitEv, &copyEv) &&
                             copyEv.entries[0].stampIndex >= 0;
                    if (copyOk) {
                        recordPagingEventOnResource(&copyEv);
                        copyOk = _accel->drainPagingForAccelMem(fbSys) && reconcilePlanes();
                    }
                } else if (!_linearShadowInfo) {
                    copyOk = fallbackCopyLinearFromVram(vidMem, vidRm, fbSys, copyLen, &waitEv, &copyEv);
                } else {
                    copyOk =
                        _accel->submitPagingCopyLinear(vidMem, vidRm, 0, fbSys, nullptr, 0, copyLen, &waitEv, &copyEv);
                    copyOk = copyOk && copyEv.entries[0].stampIndex >= 0;
                    if (copyOk) {
                        recordPagingEventOnResource(&copyEv);
                    }
                }
            }
        }
        nvrm_kpi_release_memory(_accel->getRmAdapter(), vidRm);
        if (!copyOk) {
            fbSys->release();
            return false;
        }
    } else if (_multiPlaneInfo && pendingPlanes(false)) {
        fbSys->release();
        return false;
    } else if (_linearShadowInfo) {
        IOAccelSysMemory *linearSys = accelResSysMemory(this);
        NVPagingTexBlitDesc *blits = nullptr;
        uint32_t blitCount = 0;
        if (!linearSys || !buildLinearShadowBlits(true, false, 0, 0, 0, 0, 0, 0, 0, &blits, &blitCount)) {
            fbSys->release();
            return false;
        }
        gatherPriorEvents(&waitEv);
        copyOk = _accel->submitPagingCopyTexture(linearSys, fbSys, nullptr, blits, blitCount, true, &waitEv, &copyEv);
        IOFree(blits, sizeof(NVPagingTexBlitDesc) * blitCount);
        if (!copyOk || copyEv.entries[0].stampIndex < 0) {
            fbSys->release();
            return false;
        }
        recordPagingEventOnResource(&copyEv);
        copiedFromLinearShadow = true;
    }

    if (accelResMemory(this) != vidMem || !_accel->redirectIdleMappings(vidMem, fbSys, true, snapshot)) {
        fbSys->release();
        return false;
    }
    vidMem->pruneOrphanedMappings();

    // Detach ownerRes before unwire() so deallocPhysical() does not reset pending dirty state.
    accelVidMemOwnerRes(vidMem) = nullptr;
    if (needUnwireVidMem) {
        vidMem->unwire();
    }
    OSSafeReleaseNULL(_savedVidMem);
    _savedVidMem = vidMem; // Takes ownership of the ref previously stored at +0x88.
    accelResMemory(this) = fbSys;
    accelResFlags1(this) |= 0x02U;
    _fallenBackToSysMem = true;

    NVScopedLock guard(_dirtyLock);
    if ((copiedFromLinearShadow || _multiPlaneInfo) && generation == _dirtyGeneration) {
        clearDirtyStateLocked();
    }
    if (uint8_t *rw = accelResSharedRw(this)) {
        if (_multiPlaneInfo) {
            rw[0] |= rw[0x0c] & _multiPlaneInfo->allPlanes;
        }
        if (_dirtyCoverageLost || hasPendingLinearShadowDirtyLocked()) {
            rw[0x1CU] |= 0x01U;
        } else {
            rw[0x1CU] &= static_cast<uint8_t>(~0x01U);
        }
    }
    return true;
}

bool NVResource::tryPromoteFallbackToVram() {
    NVMappingSnapshot snapshot;
    if (!snapshot.acquire(_migrationActive) || !_fallenBackToSysMem || !_savedVidMem || !_accel) {
        return false;
    }
    auto *em = _accel->getEventMachine();
    if (!em ||
        accelResPrepCount(this) != 0 ||
        _zeroFailed ||
        _pageonFailed ||
        videoOutputFailed() ||
        !reconcilePlanes()) {
        return false;
    }
    uint64_t generation;
    {
        NVScopedLock guard(_dirtyLock);
        // The tiled fallback is not a valid promotion source until its CPU edits have been uploaded.
        if (hasPendingLinearShadowDirtyLocked()) {
            return false;
        }
        generation = _dirtyGeneration;
    }
    NVAccelerator::GpuUse use(_accel);
    const uint64_t needBytes = _savedVidMem->getLength();
    if (!use || needBytes == 0 || !_accel->canAdmitVramAllocation(needBytes)) {
        return false;
    }
    IOAccelMemory *curSys = accelResMemory(this);
    NVVidMemory *const target = _savedVidMem;
    if (!_accel->redirectIdleMappings(curSys, target, false, snapshot) || !target->wire()) {
        return false;
    }
    NVRMMemoryHandle *savedRm = target->retainRmMemory();
    if (!savedRm) {
        target->unwire();
        return false;
    }

    const uint64_t sysLen = curSys->getLength();
    const uint64_t copyLen = (needBytes < sysLen) ? needBytes : sysLen;
    IOAccelEvent waitEv {};
    alignas(8) IOAccelEvent promEv {};
    gatherPriorEvents(&waitEv);
    em->initEvent(&promEv);
    IOAccelEventEntry zeroStamp {};
    bool copied;
    if (_multiPlaneInfo) {
        // A paging reset can force the gap clear even when the following COPY succeeds.
        copied = _accel->submitPagingZero(target, savedRm, needBytes, &waitEv, &promEv);
        zeroStamp = promEv.entries[0];
        em->initEvent(&promEv);
        copied = copied && copyPlanes(_multiPlaneInfo->allPlanes, true, target, savedRm, &waitEv, &promEv);
    } else {
        copied = copyLen &&
                 _accel->submitPagingCopyLinear(curSys, nullptr, 0, target, savedRm, 0, copyLen, &waitEv, &promEv);
    }
    copied = copied && promEv.entries[0].stampIndex >= 0;
    nvrm_kpi_release_memory(_accel->getRmAdapter(), savedRm);
    if (copied) {
        recordPagingEventOnResource(&promEv);
        // Staged uploads retain only the destination, so draining the source can miss this COPY.
        if (_multiPlaneInfo || curSys == accelResSysMemory(this))
            copied = waitForPagingCopy(_accel, promEv.entries[0]);
        if (copied && _multiPlaneInfo)
            copied = waitForPagingCopy(_accel, zeroStamp);
        NVScopedLock guard(_dirtyLock);
        copied = copied && generation == _dirtyGeneration;
    }
    if (!copied ||
        accelResMemory(this) != curSys ||
        _savedVidMem != target ||
        !_accel->redirectIdleMappings(curSys, target, true, snapshot)) {
        target->unwire();
        return false;
    }
    curSys->pruneOrphanedMappings();

    NVVidMemory *vidMem = target;
    _savedVidMem = nullptr;
    accelVidMemOwnerRes(vidMem) = this;
    accelResMemory(this) = vidMem;
    _fallenBackToSysMem = false;
    accelResFlags1(this) &= static_cast<uint8_t>(~(0x02U | 0x08U));

    {
        NVScopedLock guard(_dirtyLock);
        if (generation == _dirtyGeneration) {
            clearDirtyStateLocked();
            if (uint8_t *rw = accelResSharedRw(this)) {
                uint32_t faces = accelResNumFaces(this);
                if (faces == 0 || faces > 6U) {
                    faces = 1U;
                }
                auto *vidValid = reinterpret_cast<uint16_t *>(rw + 0x0CU);
                for (uint32_t f = 0; f < faces; ++f) {
                    vidValid[f] = 0xFFFFU;
                }
                rw[0x1CU] &= static_cast<uint8_t>(~0x01U);
            }
        }
    }
    if (auto *nvSysCur = OSDynamicCast(NVSysMemory, curSys)) {
        _accel->finishSysPagingPromotion(nvSysCur, accelResSysMemory(this));
    }
    curSys->release();
    return true;
}

uint64_t NVResource::publishVideoOutput(bool fullFrame) {
    const auto seed = surfaceUnlockSeed(accelDevCacheSurface(this));
    // Partial writes still depend on every pending report since the last replacement.
    if (fullFrame || seed != _videoSeed)
        ++_videoGeneration;
    _videoSeed = seed;
    if (fullFrame) {
        _videoFailed = false;
        if (_multiPlaneInfo)
            _multiPlaneInfo->lostPlanes = 0;
    }
    return _videoGeneration;
}

void NVResource::retireVideoOutput(uint64_t generation, bool valid) {
    if (valid || generation != _videoGeneration || _videoSeed != surfaceUnlockSeed(accelDevCacheSurface(this)))
        return;
    // A forced stamp or an invalid decode report must not publish either copy as a fresh frame.
    _videoFailed = true;
    if (auto *rw = accelResSharedRw(this)) {
        rw[0] &= static_cast<uint8_t>(~NVMultiPlaneIOSurfaceInfo::allPlanes);
        rw[0x0c] &= static_cast<uint8_t>(~NVMultiPlaneIOSurfaceInfo::allPlanes);
    }
}

IOAccelSysMemory *NVResource::videoReadback() {
    auto *sys = accelResSysMemory(this);
    if (!sys || videoOutputFailed())
        return nullptr;
    if (!isGpuBackedBySysmem()) {
        if (!_multiPlaneInfo)
            return nullptr;
        pageoffIfNeeded(1U, _multiPlaneInfo->allPlanes);
        auto *rw = accelResSharedRw(this);
        if (_pageoffFailed || !rw || (rw[0] & _multiPlaneInfo->allPlanes) != _multiPlaneInfo->allPlanes)
            return nullptr;
    }
    return sys;
}

bool NVResource::prepare() { return prepareForAccess(false); }

bool NVResource::prepareForAccess(bool decodeOutput) {
    if ((_nvResFlags & kNVResFlagBar1CpuVisible) && !_bar1PinnedVidMem) {
        return false;
    }
    auto *cache = accelResType(this) == 0x82U ? OSDynamicCast(NVResource, accelResSurfaceStore(this)) : this;
    if (cache) {
        if (!cache->reconcilePlanes(0) || (cache->videoOutputFailed() && !decodeOutput))
            return false;
        if (cache != this && cache->_multiPlaneInfo && cache->_fallenBackToSysMem)
            cache->tryPromoteFallbackToVram();
    }
    if (_fallenBackToSysMem) {
        bool needLinearPageon = false;
        if (!tryPromoteFallbackToVram() && _linearShadowInfo) {
            NVScopedLock dirtyGuard(_dirtyLock);
            needLinearPageon = hasPendingLinearShadowDirtyLocked();
        }
        if (needLinearPageon) {
            IOAccelEvent syncEv {};
            if (_accel && _accel->getEventMachine()) {
                _accel->getEventMachine()->initEvent(&syncEv);
            }
            pageon(&syncEv, true, 0ULL);
            NVScopedLock dirtyGuard(_dirtyLock);
            if (hasPendingLinearShadowDirtyLocked() || _pageonFailed) {
                return false;
            }
            if (uint8_t *rw = accelResSharedRw(this)) {
                rw[0x1CU] &= static_cast<uint8_t>(~0x01U);
            }
        }
    }
    if (!super::prepare()) {
        return false;
    }
    auto *storage = resolveStorageResource(this);
    auto *owner = storage == this ? this : OSDynamicCast(NVResource, storage);
    if (owner && (owner->_zeroFailed || owner->_pageonFailed || (!decodeOutput && !owner->canReadVideoOutput()))) {
        if (owner->_zeroFailed) {
            accelResFlags1(owner) |= 0x08U;
        }
        // The list unwinds earlier entries only. This entry already acquired its own prepare reference.
        super::complete();
        return false;
    }
    return true;
}

NVResource::SyncResult NVResource::syncResourceAsync(uint32_t planeIndex,
                                                     uint32_t op,
                                                     uint32_t flags,
                                                     uint32_t slice,
                                                     uint32_t level,
                                                     uint32_t zDepth,
                                                     uint64_t offset,
                                                     uint64_t length,
                                                     const IOAccelEvent *waitEv,
                                                     IOAccelEvent *outEv,
                                                     NVBlockFence *fence) {
    if (!_accel || !outEv || (op != kNVSyncOpSysToVid && op != kNVSyncOpVidToSys) || (flags & ~kNVSyncFlagSliceLevel)) {
        return SyncResult::Failed;
    }
    if (videoOutputFailed() ||
        (_multiPlaneInfo && (planeIndex >= _multiPlaneInfo->planeCount || !reconcilePlanes(1U << planeIndex))))
        return SyncResult::Failed;
    IOAccelSysMemory *sysMem = accelResSysMemory(this);
    IOAccelMemory *gpuMem = accelResMemory(this);
    if (!sysMem || !gpuMem) {
        return SyncResult::Failed;
    }
    if (gpuMem == sysMem) {
        return SyncResult::Shared;
    }

    auto *vidMem = OSDynamicCast(NVVidMemory, gpuMem);
    NVRMMemoryHandle *gpuVidRm = (vidMem != nullptr) ? vidMem->retainRmMemory() : nullptr;
    if (vidMem != nullptr && gpuVidRm == nullptr) {
        return SyncResult::Failed;
    }

    const bool toVid = (op == kNVSyncOpSysToVid);
    uint64_t generation;
    {
        NVScopedLock guard(_dirtyLock);
        generation = _dirtyGeneration;
    }
    bool isFullSync = false;
    uint64_t syncedEnd = 0;
    bool ok = false;
    if (_multiPlaneInfo) {
        const auto *rw = accelResSharedRw(this);
        if (rw &&
            (rw[toVid ? 0 : 0x0c] & (1U << planeIndex)) &&
            (!(flags & kNVSyncFlagSliceLevel) || (!slice && !level)))
            ok = copyPlanes(1U << planeIndex, toVid, gpuMem, gpuVidRm, waitEv, outEv, fence);
    } else if (_linearShadowInfo != nullptr) {
        const bool single = (flags & kNVSyncFlagSliceLevel) != 0;
        const uint32_t subX = single ? static_cast<uint32_t>(offset & 0xFFFFFFFFULL) : 0U;
        const uint32_t subY = single ? static_cast<uint32_t>(offset >> 32) : 0U;
        const uint32_t subW = single ? static_cast<uint32_t>(length & 0xFFFFFFFFULL) : 0U;
        const uint32_t subH = single ? static_cast<uint32_t>(length >> 32) : 0U;
        isFullSync = !single;
        NVPagingTexBlitDesc *blits = nullptr;
        uint32_t blitCount = 0;
        if (buildLinearShadowBlits(toVid, single, slice, level, subX, subY, subW, subH, zDepth, &blits, &blitCount)) {
            ok = _accel->submitPagingCopyTexture(
                sysMem, gpuMem, gpuVidRm, blits, blitCount, toVid, waitEv, outEv, nullptr, fence);
            IOFree(blits, sizeof(NVPagingTexBlitDesc) * blitCount);
        }
    } else {
        const uint64_t sysLen = sysMem->getLength();
        const uint64_t gpuLen = gpuMem->getLength();
        const uint64_t maxLen = (sysLen < gpuLen) ? sysLen : gpuLen;
        if (offset >= maxLen || length > maxLen - offset) {
            if (gpuVidRm != nullptr) {
                nvrm_kpi_release_memory(_accel->getRmAdapter(), gpuVidRm);
            }
            return SyncResult::Failed;
        }
        const uint64_t copyLen = (length != 0) ? length : (maxLen - offset);
        syncedEnd = offset + copyLen;
        isFullSync = (offset == 0 && copyLen >= maxLen);
        if (copyLen > 0) {
            if (toVid) {
                ok = _accel->submitPagingCopyLinear(
                    sysMem, nullptr, offset, gpuMem, gpuVidRm, offset, copyLen, waitEv, outEv, fence);
            } else {
                ok = _accel->submitPagingCopyLinear(
                    gpuMem, gpuVidRm, offset, sysMem, nullptr, offset, copyLen, waitEv, outEv, fence);
            }
        }
    }

    if (gpuVidRm) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), gpuVidRm);
    }
    if (!ok || outEv->entries[0].stampIndex < 0) {
        return SyncResult::Failed;
    }
    recordPagingEventOnResource(outEv);
    NVScopedLock dirtyGuard(_dirtyLock);
    if (generation != _dirtyGeneration) {
        return SyncResult::Failed;
    }
    if (_multiPlaneInfo) {
        if (auto *rw = accelResSharedRw(this)) {
            const uint8_t bit = static_cast<uint8_t>(1U << planeIndex);
            if (toVid)
                rw[0x0c] |= bit;
            rw[0] |= toVid ? bit : rw[0x0c] & bit;
        }
        return SyncResult::Submitted;
    }
    if (toVid) {
        if (isFullSync) {
            clearDirtyStateLocked();
        } else if (!_linearShadowInfo && !_dirtyFull && _dirtyRangeCount > 0) {
            uint32_t dstIdx = 0;
            for (uint32_t i = 0; i < _dirtyRangeCount; ++i) {
                if (_dirtyRanges[i].start >= offset && _dirtyRanges[i].end <= syncedEnd) {
                    continue;
                }
                _dirtyRanges[dstIdx++] = _dirtyRanges[i];
            }
            _dirtyRangeCount = dstIdx;
        } else if (_linearShadowInfo && !_dirtyFull && _dirtyTexRectCount > 0 && (flags & kNVSyncFlagSliceLevel) != 0) {
            const uint32_t subX = static_cast<uint32_t>(offset & 0xFFFFFFFFULL);
            const uint32_t subY = static_cast<uint32_t>(offset >> 32);
            const uint32_t subW = static_cast<uint32_t>(length & 0xFFFFFFFFULL);
            const uint32_t subH = static_cast<uint32_t>(length >> 32);
            uint32_t dstIdx = 0;
            for (uint32_t i = 0; i < _dirtyTexRectCount; ++i) {
                const NVDirtyTexRect &r = _dirtyTexRects[i];
                const bool covered = (r.slice == slice &&
                                      r.level == level &&
                                      ((subW == 0 && subH == 0) || (r.x >= subX &&
                                                                    r.y >= subY &&
                                                                    static_cast<uint32_t>(r.x) + r.w <= subX + subW &&
                                                                    static_cast<uint32_t>(r.y) + r.h <= subY + subH)));
                if (!covered) {
                    _dirtyTexRects[dstIdx++] = r;
                }
            }
            _dirtyTexRectCount = dstIdx;
        }
    }
    if (isFullSync) {
        if (uint8_t *rw = accelResSharedRw(this)) {
            uint32_t faces = accelResNumFaces(this);
            if (faces == 0 || faces > 6U) {
                faces = 1U;
            }
            auto *sysValid = reinterpret_cast<uint16_t *>(rw + 0x00U);
            auto *vidValid = reinterpret_cast<uint16_t *>(rw + 0x0CU);
            for (uint32_t f = 0; f < faces; ++f) {
                if (toVid) {
                    vidValid[f] |= 0xFFFFU;
                    sysValid[f] |= 0xFFFFU;
                } else {
                    sysValid[f] |= vidValid[f];
                }
            }
        }
    }
    return SyncResult::Submitted;
}

void NVResource::sharedRelease(IOAccelShared2 *shared) {
    // Unmap user BAR1/status VA and unpin any LRU paging cache refs immediately on client teardown.
    releaseSysPagingMappings();
    releaseBar1UserMapping();
    releaseStatusUserMapping();
    super::sharedRelease(shared);
}

static bool isCompressedKind(uint32_t kind) {
    switch (kind) {
    case NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE:
    case NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC:
    case NV_MMU_PTE_KIND_Z16_COMPRESSIBLE_DISABLE_PLC:
    case NV_MMU_PTE_KIND_S8Z24_COMPRESSIBLE_DISABLE_PLC:
    case NV_MMU_PTE_KIND_ZF32_X24S8_COMPRESSIBLE_DISABLE_PLC:
    case NV_MMU_PTE_KIND_S8_COMPRESSIBLE_DISABLE_PLC:
    case NV_MMU_PTE_KIND_Z24S8_COMPRESSIBLE_DISABLE_PLC:
        return true;
    default:
        return false;
    }
}

bool NVResource::matchesPreparedKind(NVRMVASpaceHandle *vas, uint32_t expectedKind) const {
    if (!vas || !isCompressedKind(expectedKind) || !accelResPrepCount(this) || _fallenBackToSysMem)
        return false;
    auto *memory = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (!memory)
        return false;
    NVScopedLock guard(memory->_mapLock);
    return memory->verifiedKindLocked(vas) == expectedKind;
}

bool NVResource::getResourceInfo(IOAccelGetResourceInfoReturnData *out, unsigned int *outSize) {
    const uint8_t resType = accelResType(this);
    if (resType == 0x04U) {
        return super::getResourceInfo(out, outSize);
    }
    if (resType == 0x82U) {
        const auto planeIndex = IOAccelVideoABI::planeIndex(this);
        IOAccelResource2 *backing = resolveStorageResource(this);
        if (backing && backing != this) {
            if (auto *nvBacking = OSDynamicCast(NVResource, backing)) {
                return nvBacking->getResourceInfoForPlane(planeIndex, out, outSize);
            }
        }
    }
    return getResourceInfoForPlane(0, out, outSize);
}

bool NVResource::getResourceInfoForPlane(uint32_t planeIndex,
                                         IOAccelGetResourceInfoReturnData *out,
                                         unsigned int *outSize) {
    if (!out || !outSize || *outSize < sizeof(NVResourceInfoReturn)) {
        return false;
    }

    NVResourceInfoReturn info {};
    info.magic = kNVResInfoMagic;
    if (_statusUserVa != 0) {
        info.bar1UserVa = _statusUserVa;
        info.flags |= kNVResInfoFlagStatusMapped;
    } else if (_bar1UserVa != 0) {
        info.bar1UserVa = _bar1UserVa;
        info.flags |= kNVResInfoFlagBar1Mapped;
    }

    NVMappingSnapshot snapshot;
    if ((_nvResFlags & kNVResFlagCompressed) && !snapshot.acquire(_migrationActive))
        return false;
    auto *vidMem = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (!vidMem && !(_nvResFlags & kNVResFlagCompressed))
        vidMem = _savedVidMem;
    if (vidMem) {
        NVScopedLock guard(vidMem->_mapLock);
        info.flags |= kNVResInfoFlagVram;
        info.sizeBytes = vidMem->getRmMemory() ? vidMem->getLogicalSizeBytes() : vidMem->getLength();
        const uint32_t kind = vidMem->verifiedKindLocked(nullptr, _multiPlaneInfo != nullptr);
        if (kind != NV_MMU_PTE_KIND_INVALID && !_fallenBackToSysMem) {
            info.pteKind = kind;
            info.flags |= kNVResInfoFlagPteVerified;
            if (isCompressedKind(kind))
                info.flags |= kNVResInfoFlagCompressed;
        }
    }
    if (_multiPlaneInfo) {
        if (planeIndex >= _multiPlaneInfo->planeCount || (info.flags & kNVResInfoFlagCompressed))
            return false;
        const auto &plane = _multiPlaneInfo->planes[planeIndex];
        info.flags |= kNVResInfoFlagVram | kNVResInfoFlagPitchLinear;
        if (!vidMem)
            info.sizeBytes = accelField<uint64_t>(this, kAccelResFbTotalBytesOff);
        info.reserved[0] = info.reserved[4] = plane.pitch;
        info.reserved[1] = plane.bpp << 24;
        info.reserved[2] = plane.width;
        info.reserved[3] = plane.height;
    } else if (_linearShadowInfo != nullptr) {
        info.flags |= hasPitchLinearCache() ? kNVResInfoFlagPitchLinear : kNVResInfoFlagBlockLinear;
        const NVTexLinearLevelInfo &lv0 = _linearShadowInfo->levels[0];
        info.reserved[0] = lv0.tiledRowStrideBytes;
        info.reserved[1] = static_cast<uint32_t>(lv0.yLog2) |
                           (static_cast<uint32_t>(lv0.zLog2) << 8) |
                           (static_cast<uint32_t>(lv0.blackwellGobKind) << 16) |
                           ((_linearShadowInfo->bpp & 0xFFU) << 24);
        info.reserved[2] = lv0.widthEl;
        info.reserved[3] = lv0.heightEl;
        info.reserved[4] = lv0.linearRowPitch;
    }

    memcpy(out, &info, sizeof(info));
    *outSize = static_cast<unsigned int>(sizeof(info));
    return true;
}

void NVResource::rebuildPagingBuffer() {}

uint64_t NVResource::getLevelOffset(unsigned char face, unsigned char level, int *outPitch) {
    if (_multiPlaneInfo && !face && level < _multiPlaneInfo->planeCount) {
        const auto &plane = _multiPlaneInfo->planes[level];
        if (outPitch)
            *outPitch = static_cast<int>(plane.pitch);
        return _multiPlaneInfo->base + plane.offset;
    }
    if (_linearShadowInfo != nullptr && face < _linearShadowInfo->arrayLen && level < _linearShadowInfo->mipLevels) {
        const NVTexLinearLevelInfo &lv = _linearShadowInfo->levels[level];
        if (outPitch != nullptr) {
            *outPitch = static_cast<int>(lv.tiledRowStrideBytes);
        }
        return static_cast<uint64_t>(face) * _linearShadowInfo->tiledArrayStrideBytes + lv.tiledOffsetBytes;
    }
    if (outPitch != nullptr) {
        *outPitch = static_cast<int>(_pitch);
    }
    return 0;
}

uint64_t NVResource::getBackingLevelOffset(unsigned char face, unsigned char level, int *outPitch) {
    if (_linearShadowInfo != nullptr && face < _linearShadowInfo->arrayLen && level < _linearShadowInfo->mipLevels) {
        const NVTexLinearLevelInfo &lv = _linearShadowInfo->levels[level];
        if (outPitch != nullptr) {
            *outPitch = static_cast<int>(lv.linearRowPitch);
        }
        return static_cast<uint64_t>(face) * _linearShadowInfo->linearSliceStrideBytes + lv.linearOffsetBytes;
    }
    return getLevelOffset(face, level, outPitch);
}

void NVResource::calculateIOSurfaceDeviceCacheVRAMBytes(unsigned long long *outVram, unsigned long long *outPitch) {
    uint64_t vramBytes = 0;
    uint64_t pitchBytes = 0;
    const IOSurface *surf = accelDevCacheSurface(this);

    uint32_t bpp = 0, w = 0, h = 0, linPitch = 0;
    uint64_t linOff = 0;
    const bool isBlackwellB = (_accel != nullptr && _accel->getGpuInfo().classes.clsCopy >= 0xCAB5U);
    NVMultiPlaneIOSurfaceInfo info;
    if (_accel && nvClassifyMultiPlaneIOSurfaceForVram(surf, info)) {
        if (!_multiPlaneInfo)
            _multiPlaneInfo = static_cast<NVMultiPlaneIOSurfaceInfo *>(IOMalloc(sizeof(info)));
        if (_multiPlaneInfo) {
            info.vramGeneration = _accel->_vramLossGeneration;
            *_multiPlaneInfo = info;
            _nvResFlags = 0;
            _width = info.planes[0].width;
            _height = info.planes[0].height;
            pitchBytes = _pitch = info.planes[0].pitch;
            vramBytes = alignVramAllocSizeKernel(surf->getAllocSize());
        }
    } else if (_accel != nullptr && nvClassifyIOSurfaceForVram(surf, &bpp, &w, &h, &linPitch, &linOff)) {
        uint8_t yLog2 = 0, bwGobKind = 0;
        uint32_t tiledRowStride = 0;
        uint64_t rawBytes = 0;
        const bool displayable = surf->isDisplayable();
        if (displayable) {
            computeBlockLinear2DLayout(
                isBlackwellB, w, h, bpp, &yLog2, &bwGobKind, &tiledRowStride, &rawBytes, &vramBytes);
        } else {
            // A pitch color target needs 128-byte rows even when the IOSurface has a smaller CPU pitch.
            constexpr uint32_t alignment = 128U;
            tiledRowStride = (w * bpp + alignment - 1U) & ~(alignment - 1U);
            rawBytes = static_cast<uint64_t>(tiledRowStride) * h;
            vramBytes = alignVramAllocSizeKernel(rawBytes);
        }
        pitchBytes = tiledRowStride;

        if (_linearShadowInfo == nullptr) {
            _linearShadowInfo = static_cast<NVTexLinearShadowInfo *>(IOMallocZero(sizeof(NVTexLinearShadowInfo)));
        } else {
            memset(_linearShadowInfo, 0, sizeof(NVTexLinearShadowInfo));
        }
        if (_linearShadowInfo != nullptr) {
            _linearShadowInfo->tiledArrayStrideBytes = rawBytes;
            _linearShadowInfo->linearSliceStrideBytes = linOff + static_cast<uint64_t>(linPitch) * h;
            _linearShadowInfo->bpp = bpp;
            _linearShadowInfo->mipLevels = 1U;
            _linearShadowInfo->arrayLen = 1U;
            _linearShadowInfo->blockWidth = 1U;
            _linearShadowInfo->blockHeight = 1U;
            _linearShadowInfo->is3D = 0U;
            NVTexLinearLevelInfo &lv0 = _linearShadowInfo->levels[0];
            lv0.tiledOffsetBytes = 0;
            lv0.linearOffsetBytes = linOff;
            lv0.tiledRowStrideBytes = tiledRowStride;
            lv0.linearRowPitch = linPitch;
            lv0.linearSliceStrideBytes = static_cast<uint32_t>(static_cast<uint64_t>(linPitch) * h);
            lv0.widthEl = static_cast<uint16_t>(w);
            lv0.heightEl = static_cast<uint16_t>(h);
            lv0.depthEl = 1U;
            lv0.yLog2 = yLog2;
            lv0.zLog2 = 0;
            lv0.blackwellGobKind = bwGobKind;
            _width = w;
            _height = h;
            _pitch = tiledRowStride;
            _nvResFlags = kNVResFlagLinearShadow;
            if (displayable)
                _nvResFlags |= kNVResFlagBlockLinear;
            uint32_t format = 0;
            if (displayable && linOff == 0 && translateIOSurfacePixelFormat(surf->getPixelFormat(), &format)) {
                _nvResFlags |= kNVResFlagScanout;
            }
        } else {
            vramBytes = 0;
            pitchBytes = 0;
        }
    }

    if (outVram != nullptr)
        *outVram = vramBytes;
    if (outPitch != nullptr)
        *outPitch = pitchBytes;
}

bool NVResource::addToAperture() {
    NVAccelerator::GpuUse use(_accel);
    if (!use)
        return false;
    if (_apertureDesc != nullptr) {
        return true;
    }
    auto *vidMem = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (!vidMem || !vidMem->isBar1CpuVisible() || !vidMem->prepare()) {
        return false;
    }
    setBar1Range(_apertureDesc, createBar1Descriptor(vidMem));
    if (!_apertureDesc) {
        vidMem->complete();
        return false;
    }
    vidMem->retain();
    _apertureVidMem = vidMem;
    return true;
}

void NVResource::removeFromAperture() {
    setBar1Range(_apertureDesc, nullptr);
    if (_apertureVidMem) {
        _apertureVidMem->complete();
        OSSafeReleaseNULL(_apertureVidMem);
    }
}

IOMemoryDescriptor *NVResource::getApertureMemoryDescriptor(unsigned long long *outOffset) {
    if (outOffset != nullptr) {
        *outOffset = 0;
    }
    return _apertureDesc;
}

OSDefineMetaClassAndStructors(NVSysMemory, super);

NVSysMemory *NVSysMemory::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init(IOGraphicsAccelerator2*) on the returned object.
    auto *m = OSTypeAlloc(NVSysMemory);
    if (m == nullptr) {
        return nullptr;
    }
    m->_dmaLock = IOLockAlloc();
    if (!m->_dmaLock) {
        m->release();
        return nullptr;
    }
    m->_accel = accel;
    return m;
}

bool NVSysMemory::releasePagingMapping(bool closeCache) {
    return !_accel || _accel->evictSysPagingCacheEntry(this, closeCache);
}

uint32_t NVSysMemory::bumpPagingTouchCount() { return __atomic_add_fetch(&_pagingTouchCount, 1U, __ATOMIC_RELAXED); }

IOReturn NVSysMemory::setPurgeable(unsigned int state, unsigned int *outPrev) {
    if (state == kIOMemoryPurgeableKeepCurrent) {
        return super::setPurgeable(state, outPrev);
    }
    if (state != kIOMemoryPurgeableNonVolatile && !releasePagingMapping(true))
        return kIOReturnBusy;
    const IOReturn rc = super::setPurgeable(state, outPrev);
    if (rc == kIOReturnSuccess && state == kIOMemoryPurgeableNonVolatile && _accel != nullptr) {
        _accel->reopenSysPagingCacheEntry(this);
    }
    return rc;
}

void NVSysMemory::orphanIt() {
    releasePagingMapping(true);
    super::orphanIt();
}

void NVSysMemory::unorphanIt(IOAccelShared2 *shared) {
    super::unorphanIt(shared);
    if (_accel != nullptr) {
        _accel->reopenSysPagingCacheEntry(this);
    }
}

void NVSysMemory::unwire() {
#ifdef DEBUG
    static bool warned = false;
    if (_accel &&
        !_accel->isAcceleratorLockedByCurrentThread() &&
        !__atomic_exchange_n(&warned, true, __ATOMIC_RELAXED))
        NVGFX_LOG("NVSysMemory::unwire called without accelerator lock");
#endif
    if (_freeing) {
        super::unwire();
        return;
    }
    retain();
    super::unwire();
    release();
}

void NVSysMemory::free() {
    _freeing = true;
    releasePagingMapping(true);
    _accel = nullptr;
    if (_dmaLock) {
        IOLockFree(_dmaLock);
        _dmaLock = nullptr;
    }
    super::free();
}

OSDefineMetaClassAndStructors(NVVidMemory, super);

NVVidMemory *NVVidMemory::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init(accel, shared, res, size, priv) on the returned object.
    auto *m = OSTypeAlloc(NVVidMemory);
    if (m == nullptr) {
        return nullptr;
    }
    m->_mapLock = IOLockAlloc();
    m->_bindingLock = IOLockAlloc();
    if (!m->_mapLock || !m->_bindingLock) {
        m->release();
        return nullptr;
    }
    m->_accel = accel;
    m->_pagingTag = accel->allocatePagingTag();
    return m;
}

bool NVVidMemory::init(
    IOGraphicsAccelerator2 *accel, IOAccelShared2 *shared, IOAccelResource2 *res, unsigned long long size, void *priv) {
    if (!super::init(accel, shared, res, size, priv)) {
        return false;
    }
    _nvResFlags = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(priv));
    return true;
}

bool NVVidMemory::isPrivateAllocation() {
    constexpr uint32_t excluded =
        kNVResFlagBar1CpuVisible | kNVResFlagLinearShadow | kNVResFlagStatusPage | kNVResFlagScanout;
    auto *owner = accelVidMemOwnerRes(this);
    return !(_nvResFlags & excluded) && owner && !accelDevCacheSurface(owner) && !accelResSysMemory(owner);
}

IOAccelMemoryMap *NVVidMemory::createMappingInTaskAtAddressLength(IOAccelTask *task,
                                                                  unsigned int options,
                                                                  unsigned long long address,
                                                                  unsigned long long length) {
    NVExternalMapOperation guard(_accel);
    auto *map = super::createMappingInTaskAtAddressLength(task, options, address, length);
    // Publish a verified kind before the first render pass without retaining a submission pin.
    constexpr uint32_t required = kNVResFlagCompressed | kNVResFlagBlockLinear;
    if (map &&
        task &&
        (_nvResFlags & required) == required &&
        isPrivateAllocation() &&
        map->getGPUVirtualAddress() &&
        map->getLength() == getLength() &&
        map->prepare())
        map->complete();
    return map;
}

void NVVidMemory::unwire() {
    // Eviction borrows the object until list removal. free() already owns final teardown.
    if (_freeing) {
        super::unwire();
        return;
    }
    {
        NVScopedLock guard(_mapLock);
        if (_externalPinCount || _unwiring) {
            return;
        }
        _unwiring = true;
    }
    retain();
    auto *owner = OSDynamicCast(NVResource, accelVidMemOwnerRes(this));
    bool canUnwire = !owner || (owner->reconcilePlanes() && !owner->_pageonFailed && !owner->_zeroFailed);
    if (canUnwire && requirePageoff()) {
        canUnwire = owner && owner->prepareForEviction() && !requirePageoff();
        if (canUnwire) {
            // The completed preflight suppresses IOAccel's normal readback and its corresponding wait.
            finishAllEvent();
        }
    }
    if (canUnwire) {
        super::unwire();
    }
    {
        NVScopedLock guard(_mapLock);
        _unwiring = false;
    }
    release();
}

// Allocate the retry record with the bindings so final release never needs memory to preserve a failed detach.
struct NVVramRetirement {
    NVVramRetirement *next;
    NVAccelerator::VramAllocation allocation;
    NVRMDisplaySurfaceHandle *surface;
    uint64_t tag;
    uint32_t capacity;
    uint32_t count;

    NVVidMemory::Binding *bindings() { return reinterpret_cast<NVVidMemory::Binding *>(this + 1); }
    void destroy() { IOFree(this, sizeof(*this) + sizeof(NVVidMemory::Binding) * capacity); }
};

void NVVidMemory::free() {
    _freeing = true;
    deallocPhysical();
    if (_retirement) {
        _retirement->destroy();
        _retirement = nullptr;
        _bindings = nullptr;
        _bindingCount = 0;
    }
    IOLock *mapLock = _mapLock;
    IOLock *bindingLock = _bindingLock;
    _accel = nullptr;
    super::free();
    if (bindingLock)
        IOLockFree(bindingLock);
    if (mapLock) {
        IOLockFree(mapLock);
    }
}

void NVVidMemory::lockMaps() {
    if (_mapLock != nullptr) {
        IOLockLock(_mapLock);
    }
}

void NVVidMemory::unlockMaps() {
    if (_mapLock != nullptr) {
        IOLockUnlock(_mapLock);
    }
}

bool NVVidMemory::growBindingsLocked() {
    if (_retirement && _bindingCount < _retirement->capacity)
        return true;
    if (_bindingCount > UINT32_MAX / 2)
        return false;
    const uint32_t capacity = _bindingCount ? _bindingCount * 2 : 1;
    auto *record = static_cast<NVVramRetirement *>(IOMalloc(sizeof(NVVramRetirement) + sizeof(Binding) * capacity));
    if (!record)
        return false;
    record->capacity = capacity;
    if (_retirement) {
        memcpy(record->bindings(), _bindings, sizeof(Binding) * _bindingCount);
        _retirement->destroy();
    }
    _retirement = record;
    _bindings = record->bindings();
    return true;
}

bool NVVidMemory::readResetGeneration(uint32_t &generation) const {
    const auto *base = static_cast<const uint8_t *>(_accel->getStampCpuPtr());
    if (!base || NVAccelerator::kNVGlobalResetGenOff + sizeof(generation) > _accel->getStampMemSize())
        return false;
    generation = __atomic_load_n(reinterpret_cast<const uint32_t *>(base + NVAccelerator::kNVGlobalResetGenOff),
                                 __ATOMIC_ACQUIRE);
    return true;
}

uint32_t NVVidMemory::verifiedKindLocked(NVRMVASpaceHandle *vas, bool sharedPlanes) const {
    if (!_rmMem ||
        _retiring ||
        _unwiring ||
        _purgeable ||
        _bindingFault ||
        _bindingActive ||
        (!_bindingCount || (!sharedPlanes && _bindingCount != 1)))
        return NV_MMU_PTE_KIND_INVALID;
    uint32_t generation;
    if (!readResetGeneration(generation))
        return NV_MMU_PTE_KIND_INVALID;
    uint32_t kind = NV_MMU_PTE_KIND_INVALID;
    for (uint32_t i = 0; i < _bindingCount; ++i) {
        const Binding &binding = _bindings[i];
        // Private video mappings do not supply a task PTE. All live task aliases must agree.
        if (sharedPlanes && !binding.map)
            continue;
        if (!binding.map ||
            !binding.vas ||
            (vas && (binding.vas != vas || !binding.map->getPrepareCount())) ||
            binding.kind == NV_MMU_PTE_KIND_INVALID ||
            generation != binding.resetGeneration ||
            (kind != NV_MMU_PTE_KIND_INVALID && kind != binding.kind))
            return NV_MMU_PTE_KIND_INVALID;
        kind = binding.kind;
    }
    return kind;
}

bool NVVidMemory::bindTask(NVMemoryMap *map, NVRMVASpaceHandle *vas, uint64_t gpuVa, uint64_t length) {
    NVScopedLock bindingGuard(_bindingLock);
    lockMaps();
    if (!map ||
        !gpuVa ||
        !length ||
        __atomic_load_n(&map->_boundVidObj, __ATOMIC_ACQUIRE) ||
        !_rmMem ||
        _retiring ||
        _bindingFault ||
        length > getLogicalSizeBytes() ||
        !growBindingsLocked()) {
        unlockMaps();
        return false;
    }
    // The binding lock pins the range through RM rollback without holding the map lock.
    _bindingActive = true;
    auto *rm = _rmMem;
    const uint64_t offset = _rmSubOffset;
    constexpr uint32_t excluded = kNVResFlagBar1CpuVisible | kNVResFlagLinearShadow | kNVResFlagScanout;
    const uint32_t purgeGeneration = _purgeGeneration;
    auto *owner = OSDynamicCast(NVResource, accelVidMemOwnerRes(this));
    const bool candidate = vas &&
                           !_purgeable &&
                           ((_nvResFlags & kNVResFlagCompressed) || (owner && owner->_multiPlaneInfo)) &&
                           !(_nvResFlags & excluded) &&
                           !isSubAllocated() &&
                           !offset &&
                           length == getLength();
    unlockMaps();

    auto *adapter = _accel->getRmAdapter();
    uint32_t generation = 0;
    const bool verify = candidate && readResetGeneration(generation);
    uint64_t actual = 0;
    const IOReturn result = nvrm_kpi_map_gpu_va(adapter, vas, rm, gpuVa, offset, length, 0, &actual);
    uint32_t kind = NV_MMU_PTE_KIND_INVALID;
    if (verify &&
        result == kIOReturnSuccess &&
        actual == gpuVa &&
        nvrm_kpi_query_mapping_kind(adapter, vas, gpuVa, length, &kind) != kIOReturnSuccess)
        kind = NV_MMU_PTE_KIND_INVALID;
    lockMaps();
    bool accepted = false;
    if (result == kIOReturnSuccess && actual) {
        accepted =
            actual == gpuVa && !_retiring && !_bindingFault && !__atomic_load_n(&map->_boundVidObj, __ATOMIC_ACQUIRE);
        if (!accepted) {
            unlockMaps();
            const IOReturn rc = nvrm_kpi_unmap_gpu_va_checked(adapter, vas, rm, actual);
            lockMaps();
            if (rc == kIOReturnSuccess) {
                actual = 0;
            } else {
                _bindingFault = true;
            }
        }
        if (actual) {
            nvrm_kpi_vaspace_retain(vas);
            if (!accepted || purgeGeneration != _purgeGeneration)
                kind = NV_MMU_PTE_KIND_INVALID;
            _bindings[_bindingCount++] = Binding {accepted ? map : nullptr, vas, actual, kind, generation};
            if (accepted) {
                map->_mappedGpuVa = actual;
                __atomic_store_n(&map->_boundVidObj, this, __ATOMIC_RELEASE);
            }
        }
    }
    _bindingActive = false;
    unlockMaps();
    return accepted;
}

bool NVVidMemory::unbind(NVMemoryMap *map, NVRMVASpaceHandle *vas, uint64_t va) {
    NVScopedLock bindingGuard(_bindingLock);
    lockMaps();
    for (uint32_t i = 0; i < _bindingCount; ++i) {
        const Binding binding = _bindings[i];
        if (binding.map != map || (!map && (binding.vas != vas || binding.gpuVa != va))) {
            continue;
        }
        _bindingActive = true;
        _bindings[i] = _bindings[--_bindingCount];
        if (map) {
            map->_mappedGpuVa = 0;
            __atomic_store_n(&map->_boundVidObj, static_cast<NVVidMemory *>(nullptr), __ATOMIC_RELEASE);
        }
        auto *rm = _rmMem;
        auto *adapter = _accel->getRmAdapter();
        unlockMaps();
        const bool ok = nvrm_kpi_unmap_gpu_va_checked(adapter, binding.vas, rm, binding.gpuVa) == kIOReturnSuccess;
        if (ok && binding.vas) {
            nvrm_kpi_vaspace_free(adapter, binding.vas);
        }
        lockMaps();
        if (!ok) {
            // Keep the failed translation and its address space until physical retirement retries it.
            _bindings[_bindingCount++] = Binding {nullptr, binding.vas, binding.gpuVa, NV_MMU_PTE_KIND_INVALID, 0};
            _bindingFault = true;
        }
        _bindingActive = false;
        unlockMaps();
        return ok;
    }
    const bool detached = map && __atomic_load_n(&map->_boundVidObj, __ATOMIC_ACQUIRE) != this;
    unlockMaps();
    return detached;
}

bool NVVidMemory::matchForReuse(void *priv, unsigned long long size) {
    if (isBar1CpuVisible() || !super::matchForReuse(priv, size)) {
        return false;
    }
    const uint32_t wantFlags = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(priv));
    NVScopedLock guard(_mapLock);
    // A live pooled range must pass through retirement and scrub before changing owners.
    return !isSubAllocated() &&
           !_externalPinCount &&
           !_unwiring &&
           !_retiring &&
           !_bindingFault &&
           _nvResFlags == wantFlags;
}

IOReturn NVVidMemory::setPurgeable(unsigned int state, unsigned int *outPrev) {
    if (isBar1CpuVisible()) {
        if (outPrev) {
            *outPrev = 2U;
        }
        return kIOReturnSuccess;
    }
    auto *owner = OSDynamicCast(NVResource, accelVidMemOwnerRes(this));
    const bool multiPlane = owner && owner->_multiPlaneInfo;
    if (multiPlane && state != kIOMemoryPurgeableKeepCurrent && state != kIOMemoryPurgeableNonVolatile) {
        NVScopedLock guard(_mapLock);
        if (_externalPinCount)
            return kIOReturnBusy;
    }
    const bool unpurge = state == kIOMemoryPurgeableNonVolatile;
    NVAccelerator::GpuUse use(unpurge ? _accel : nullptr);
    if (unpurge && !use)
        return kIOReturnNotReady;
    const IOReturn rc = super::setPurgeable(state, outPrev);
    if (rc != kIOReturnSuccess) {
        return rc;
    }
    if (((_nvResFlags & kNVResFlagCompressed) || multiPlane) && state != kIOMemoryPurgeableKeepCurrent) {
        NVScopedLock guard(_mapLock);
        _purgeable = state != kIOMemoryPurgeableNonVolatile;
        if (_purgeable) {
            ++_purgeGeneration;
            for (uint32_t i = 0; i < _bindingCount; ++i)
                _bindings[i].kind = NV_MMU_PTE_KIND_INVALID;
        }
    }
    if (unpurge && !getRmMemory()) {
        (void)wire();
        if (!getRmMemory() && _accel && _accel->freeToPrepareMemory(this))
            complete();
        if (!getRmMemory())
            return kIOReturnNoMemory;
    }
    return rc;
}

bool NVVidMemory::allocPhysical() {
    NVAccelerator::GpuUse use(_accel);
    if (!use)
        return false;
    lockMaps();
    if (_retiring || _bindingFault) {
        unlockMaps();
        return false;
    }
    if (_rmMem != nullptr) {
        unlockMaps();
        return true;
    }
    const uint32_t resFlags = _nvResFlags;
    NVAccelerator *accel = _accel;
    unlockMaps();

    if (accel == nullptr || accel->getRmAdapter() == nullptr) {
        return false;
    }
    const uint64_t len = getLength();
    if (len == 0) {
        return false;
    }

    const bool privateStorage = isPrivateAllocation();
    NVAccelerator::VramAllocation allocation {};
    const auto result =
        !resFlags && privateStorage ? accel->allocVram(len, allocation) : NVAccelerator::VramResult::Bypass;
    if (result == NVAccelerator::VramResult::Failed)
        return false;
    if (result == NVAccelerator::VramResult::Ready) {
        lockMaps();
        if (_rmMem || _retiring || _bindingFault || (!_retirement && !growBindingsLocked())) {
            const bool ready = _rmMem && !_retiring && !_bindingFault;
            unlockMaps();
            accel->returnVram(allocation, false);
            accel->trimVram(false);
            return ready;
        }
        // Only hardware-cleared ranges reach this publication point, including lazy wire and unpurge.
        _rmMemDesc = allocation.desc;
        _rmSubOffset = allocation.offset;
        _vramSlabIdx = allocation.index;
        _pagingGpuVa = allocation.pagingVa;
        _pagingMappedRm = allocation.rm;
        _subAllocZeroed = true;
        _rmMem = allocation.rm;
        unlockMaps();
        return true;
    }

    uint32_t allocFlags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_WRITE_COMB | NVRM_MEM_FLAG_GPU_CACHED;
    if ((resFlags & kNVResFlagBar1CpuVisible) != 0) {
        allocFlags |= NVRM_MEM_FLAG_CPU_VISIBLE;
    } else {
        if ((resFlags & kNVResFlagCompressed) != 0) {
            allocFlags |= NVRM_MEM_FLAG_COMPRESSED;
        }
        if ((resFlags & kNVResFlagDepthZ16) != 0) {
            allocFlags |= NVRM_MEM_FLAG_DEPTH_Z16;
        } else if ((resFlags & kNVResFlagDepthZ24S8) != 0) {
            allocFlags |= NVRM_MEM_FLAG_DEPTH_Z24S8;
        } else if ((resFlags & kNVResFlagDepthZ32F) != 0) {
            allocFlags |= NVRM_MEM_FLAG_DEPTH_Z32F;
        } else if ((resFlags & kNVResFlagDepthZ32FS8) != 0) {
            allocFlags |= NVRM_MEM_FLAG_DEPTH_Z32FS8;
        } else if ((resFlags & kNVResFlagStencilS8) != 0) {
            allocFlags |= NVRM_MEM_FLAG_STENCIL_S8;
        }
    }
    if ((resFlags & kNVResFlagBlockLinear) != 0) {
        allocFlags |= NVRM_MEM_FLAG_BLOCK_LINEAR;
    }
    if ((resFlags & kNVResFlagScanout) != 0) {
        allocFlags |= NVRM_MEM_FLAG_SCANOUT | NVRM_MEM_FLAG_CONTIGUOUS;
        allocFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
    }
    if (privateStorage)
        allocFlags |= NVRM_MEM_FLAG_ALLOW_4K;
    if ((resFlags & kNVResFlagBar1CpuVisible) == 0 && len >= kHugePageSizeBytes && (len & kHugePageMask) == 0) {
        allocFlags |= NVRM_MEM_FLAG_HUGE_PAGE;
    }

    NVRMMemoryHandle *newRm = nullptr;
    NVRMMemoryDesc newDesc {};
    const IOReturn rc = accel->allocateVramBacking(len, allocFlags, &newRm, &newDesc);
    if (rc != kIOReturnSuccess || newRm == nullptr) {
        return false;
    }

    lockMaps();
    if (_rmMem || _retiring || _bindingFault || (!_retirement && !growBindingsLocked())) {
        const bool ready = _rmMem && !_retiring && !_bindingFault;
        unlockMaps();
        nvrm_kpi_free_memory(accel->getRmAdapter(), newRm);
        return ready;
    }
    _rmMem = newRm;
    _rmMemDesc = newDesc;
    _rmSubOffset = 0;
    _vramSlabIdx = -1;
    _subAllocZeroed = false;
    unlockMaps();
    accel->accountVramAlloc(newDesc.sizeBytes);
    return true;
}

NVRMMemoryHandle *NVVidMemory::retainRmMemory() {
    lockMaps();
    NVRMMemoryHandle *rm = _retiring ? nullptr : _rmMem;
    if (rm != nullptr) {
        nvrm_kpi_retain_memory(rm);
    }
    unlockMaps();
    return rm;
}

NVVidMemory *NVResource::retainDisplayMemory() {
    NVScopedLock guard(_dirtyLock);
    if (!_externalPins && __atomic_test_and_set(&_migrationActive, __ATOMIC_ACQUIRE)) {
        return nullptr;
    }
    auto *memory = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (memory) {
        memory->retain();
    }
    if (!_externalPins) {
        __atomic_clear(&_migrationActive, __ATOMIC_RELEASE);
    }
    return memory;
}

bool NVResource::pinForDisplay(NVVidMemory *memory) {
    if (!memory) {
        return false;
    }
    // Match physical teardown's map-before-dirty order. Publish both pins only after excluding migration.
    NVScopedLock mapGuard(memory->_mapLock);
    if (memory->_unwiring ||
        !memory->_rmMem ||
        !memory->isScanout() ||
        memory->isSubAllocated() ||
        memory->getRmSubOffset() ||
        memory->_externalPinCount == UINT32_MAX) {
#ifdef DEBUG
        const unsigned flags = memory->_unwiring |
                               (!memory->_rmMem << 1) |
                               (!memory->isScanout() << 2) |
                               (memory->isSubAllocated() << 3) |
                               ((memory->getRmSubOffset() != 0) << 4) |
                               ((memory->_externalPinCount == UINT32_MAX) << 5);
        mapGuard.unlock();
        if (displayDebugEnabled()) {
            NVGFX_LOG("display pin failed unwiring/noRM/nonScanout/slab/offset/overflow=0x%x", flags);
        }
#endif
        return false;
    }
    NVScopedLock dirtyGuard(_dirtyLock);
    if (!_externalPins && __atomic_test_and_set(&_migrationActive, __ATOMIC_ACQUIRE)) {
#ifdef DEBUG
        dirtyGuard.unlock();
        mapGuard.unlock();
        if (displayDebugEnabled()) {
            NVGFX_LOG("display pin failed migration active");
        }
#endif
        return false;
    }
    const auto *rw = accelResSysMemory(this) ? accelResSharedRw(this) : nullptr;
    const bool sysValid = rw && (rw[0] & 1U);
    const bool pendingUpload = sysValid && (!(rw[0x0C] & 1U) ||
                                            (rw[0x1C] & 1U) ||
                                            _fullPageonRequired ||
                                            _dirtyFull ||
                                            _dirtyRangeCount ||
                                            _dirtyTexRectCount);
    if (accelResMemory(this) != memory || accelResPrepCount(this) == 0U || _fallenBackToSysMem || pendingUpload) {
#ifdef DEBUG
        const unsigned flags = (accelResMemory(this) != memory) |
                               ((accelResPrepCount(this) == 0U) << 1) |
                               (_fallenBackToSysMem << 2) |
                               (pendingUpload << 3) |
                               (sysValid << 4) |
                               ((rw && !(rw[0x0C] & 1U)) << 5) |
                               ((rw && (rw[0x1C] & 1U)) << 6) |
                               (_fullPageonRequired << 7) |
                               (_dirtyFull << 8) |
                               ((_dirtyRangeCount != 0) << 9) |
                               ((_dirtyTexRectCount != 0) << 10);
#endif
        if (_externalPins == 0U) {
            __atomic_clear(&_migrationActive, __ATOMIC_RELEASE);
        }
#ifdef DEBUG
        dirtyGuard.unlock();
        mapGuard.unlock();
        if (displayDebugEnabled()) {
            NVGFX_LOG(
                "display pin failed mismatch/unprepared/fallback/upload/sys/noVRAM/cpu/pageon/full/range/rect=0x%x",
                flags);
        }
#endif
        return false;
    }
    ++_externalPins;
    ++memory->_externalPinCount;
    memory->retain();
    return true;
}

bool NVResource::mapVideoBacking(NVVidMemory *memory, NVRMVASpaceHandle *vas, uint32_t flags, uint64_t &va) {
    if (!_multiPlaneInfo || !memory || !vas || (_videoFailed && (flags & NVRM_MEM_FLAG_READ_ONLY)))
        return false;
    NVScopedLock bindingGuard(memory->_bindingLock);
    NVScopedLock mapGuard(memory->_mapLock);
    if (!memory->_rmMem ||
        memory->_unwiring ||
        memory->_retiring ||
        memory->_bindingFault ||
        memory->_purgeable ||
        memory->_externalPinCount == UINT32_MAX ||
        !memory->growBindingsLocked())
        return false;
    {
        NVScopedLock dirtyGuard(_dirtyLock);
        if (accelResMemory(this) != memory ||
            _fallenBackToSysMem ||
            (!_externalPins && __atomic_test_and_set(&_migrationActive, __ATOMIC_ACQUIRE)))
            return false;
        ++_externalPins;
        ++memory->_externalPinCount;
        memory->retain();
    }
    const uint64_t offset = memory->getRmSubOffset(), size = memory->getLogicalSizeBytes();
    auto *rm = memory->getRmMemory();
    mapGuard.unlock();
    if (!size ||
        nvrm_kpi_map_gpu_va(_accel->getRmAdapter(), vas, rm, 0, offset, size, flags, &va) != kIOReturnSuccess ||
        !va) {
        bindingGuard.unlock();
        unpinBacking(memory);
        return false;
    }
    // Failed unmaps stay in the physical retirement list with their address space retained.
    nvrm_kpi_vaspace_retain(vas);
    mapGuard.lock();
    memory->_bindings[memory->_bindingCount++] = NVVidMemory::Binding {nullptr, vas, va, NV_MMU_PTE_KIND_INVALID, 0};
    return true;
}

void NVResource::unmapVideoBacking(NVVidMemory *memory, NVRMVASpaceHandle *vas, uint64_t va) {
    if (!memory->unbind(nullptr, vas, va))
        NVGFX_LOG("Video VA detach failed, quarantining backing until retirement");
    unpinBacking(memory);
}

void NVResource::unpinBacking(NVVidMemory *memory) {
    {
        NVScopedLock mapGuard(memory->_mapLock);
        NVScopedLock dirtyGuard(_dirtyLock);
        --memory->_externalPinCount;
        if (--_externalPins == 0U) {
            __atomic_clear(&_migrationActive, __ATOMIC_RELEASE);
        }
    }
    memory->release();
}

NVRMDisplaySurfaceHandle *NVVidMemory::acquireDisplaySurface(NVRMOpenAdapter *adapter,
                                                             const NVRMDisplaySurfaceDesc &desc) {
    lockMaps();
    const uint64_t logical = getLogicalSizeBytes();
    const uint64_t length = getLength();
    if (_rmMem == nullptr ||
        isSubAllocated() ||
        getRmSubOffset() != 0ULL ||
        !isScanout() ||
        _accel == nullptr ||
        adapter == nullptr ||
        _accel->getRmAdapter() != adapter ||
        !nvrmDisplaySurfaceFits(&desc, _rmMemDesc.flags, logical < length ? logical : length)) {
        unlockMaps();
        return nullptr;
    }
    if (_displaySurf != nullptr &&
        _displayDesc.width == desc.width &&
        _displayDesc.height == desc.height &&
        _displayDesc.pixelFormat == desc.pixelFormat &&
        _displayDesc.pitch == desc.pitch &&
        _displayDesc.blockLinear == desc.blockLinear &&
        _displayDesc.log2GobsPerBlockY == desc.log2GobsPerBlockY) {
        NVRMDisplaySurfaceHandle *cached = _displaySurf;
        nvrm_kpi_display_surface_retain(cached);
        unlockMaps();
        return cached;
    }
    NVRMMemoryHandle *rmMem = _rmMem;
    nvrm_kpi_retain_memory(rmMem);
    unlockMaps();

    NVRMDisplaySurfaceDesc createDesc = desc;
    createDesc.rmMemory = rmMem;

    NVRMDisplaySurfaceHandle *newSurf = nullptr;
    const IOReturn rc = nvrm_kpi_display_surface_create(adapter, &createDesc, &newSurf);
    nvrm_kpi_release_memory(adapter, rmMem);
    if (rc != kIOReturnSuccess || newSurf == nullptr) {
        return nullptr;
    }

    lockMaps();
    if (_rmMem != rmMem || isSubAllocated() || getRmSubOffset() != 0ULL) {
        unlockMaps();
        nvrm_kpi_display_surface_destroy(adapter, newSurf);
        return nullptr;
    }
    NVRMDisplaySurfaceHandle *oldSurf = _displaySurf;
    _displaySurf = newSurf;
    _displayDesc = desc;
    nvrm_kpi_display_surface_retain(newSurf);
    unlockMaps();
    if (oldSurf != nullptr) {
        nvrm_kpi_display_surface_destroy(adapter, oldSurf);
    }
    return newSurf;
}

bool NVVidMemory::acquirePagingGpuVa(NVRMMemoryHandle *expectedRm, uint64_t *outVa, uint32_t &slabSlot) {
    if (expectedRm == nullptr || outVa == nullptr) {
        return false;
    }
    *outVa = 0;
    lockMaps();
    if (_retiring ||
        _rmMem == nullptr ||
        _rmMem != expectedRm ||
        _accel == nullptr ||
        _accel->getRmAdapter() == nullptr) {
        unlockMaps();
        return false;
    }
    if (_pagingGpuVa != 0 && _pagingMappedRm == expectedRm) {
        // Cover the gap between preparation and insertion in the paging retire ring.
        if (_vramSlabIdx >= 0) {
            NVScopedLock guard(_accel->_vramSlabLock);
            ++_accel->_vramSlabs[_vramSlabIdx].pagingPins;
            slabSlot = static_cast<uint32_t>(_vramSlabIdx) + 1;
        }
        *outVa = _pagingGpuVa;
        unlockMaps();
        return true;
    }
    if (_vramSlabIdx >= 0) {
        unlockMaps();
        return false;
    }
    nvrm_kpi_retain_memory(expectedRm);
    const uint64_t mapBytes = (_rmMemDesc.sizeBytes > 0) ? _rmMemDesc.sizeBytes : getLength();
    unlockMaps();
    if (mapBytes == 0) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), expectedRm);
        return false;
    }
    uint64_t gpuVa = 0;
    const IOReturn mapRc = nvrm_kpi_map_gpu_va(_accel->getRmAdapter(), nullptr, expectedRm, 0, 0, mapBytes, 0, &gpuVa);
    if (mapRc != kIOReturnSuccess || gpuVa == 0) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), expectedRm);
        return false;
    }
    lockMaps();
    if (_rmMem == expectedRm && _vramSlabIdx < 0) {
        if (_pagingGpuVa != 0 && _pagingMappedRm == expectedRm) {
            const uint64_t existingVa = _pagingGpuVa;
            unlockMaps();
            nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), nullptr, expectedRm, gpuVa);
            nvrm_kpi_release_memory(_accel->getRmAdapter(), expectedRm);
            *outVa = existingVa;
            return true;
        }
        _pagingGpuVa = gpuVa;
        _pagingMappedRm = expectedRm;
        unlockMaps();
        nvrm_kpi_release_memory(_accel->getRmAdapter(), expectedRm);
        *outVa = gpuVa;
        return true;
    }
    unlockMaps();
    nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), nullptr, expectedRm, gpuVa);
    nvrm_kpi_release_memory(_accel->getRmAdapter(), expectedRm);
    return false;
}

void NVAccelerator::deferVram(NVVramRetirement *record) {
    NVScopedLock guard(_vramSlabLock);
    record->next = _pendingVram;
    _pendingVram = record;
}

bool NVAccelerator::retireVram(NVVramRetirement *record, bool evicted) {
    const auto &allocation = record->allocation;
    if (!_rmAdapter) {
        deferVram(record);
        return false;
    }
    if (record->surface) {
        nvrm_kpi_display_surface_destroy(_rmAdapter, record->surface);
        record->surface = nullptr;
    }
    const bool pooled = allocation.index >= 0;
    const bool retired = drainPagingForTag(record->tag, pooled ? nullptr : allocation.rm);
    auto *bindings = record->bindings();
    uint32_t failed = 0;
    for (uint32_t i = 0; i < record->count; ++i) {
        const auto &entry = bindings[i];
        if (nvrm_kpi_unmap_gpu_va_checked(_rmAdapter, entry.vas, allocation.rm, entry.gpuVa) != kIOReturnSuccess) {
            bindings[failed++] = entry;
        } else if (entry.vas) {
            nvrm_kpi_vaspace_free(_rmAdapter, entry.vas);
        }
    }
    record->count = failed;
    bool detached = !failed && (pooled || retired);
    if (detached && !pooled && allocation.pagingVa)
        detached =
            nvrm_kpi_unmap_gpu_va_checked(_rmAdapter, nullptr, allocation.rm, allocation.pagingVa) == kIOReturnSuccess;
    if (!detached) {
        deferVram(record);
        return false;
    }
    if (pooled) {
        // Late transfers pin the backing through retirement, even after the IOAccel object is gone.
        returnVram(allocation, evicted || !retired);
    } else {
        nvrm_kpi_free_memory(_rmAdapter, allocation.rm);
        accountVramFree(allocation.desc.sizeBytes);
    }
    record->destroy();
    return true;
}

bool NVAccelerator::retryVramRetirements() {
    NVScopedLock guard(_vramSlabLock);
    if (!_pendingVram)
        return false;
    // Late frees can enqueue a second batch while resume is retiring the first.
    ++_retiringBatches;
    auto *pending = _pendingVram;
    _pendingVram = nullptr;
    guard.unlock();
    // Retry one snapshot. Persistent failures remain queued for the next pressure or shutdown pass.
    bool freed = false;
    while (pending) {
        auto *record = pending;
        pending = record->next;
        const bool direct = record->allocation.index < 0;
        if (retireVram(record, true) && direct)
            freed = true;
    }
    guard.lock();
    --_retiringBatches;
    return freed;
}

void NVVidMemory::deallocPhysical() {
    NVAccelerator::GpuUse use(_accel);
    lockMaps();
    if (_externalPinCount || _retiring) {
        unlockMaps();
        return;
    }
    _retiring = true;
    const bool pooled = isSubAllocated();
    unlockMaps();
    if (pooled && use)
        finishAllEvent();
    NVScopedLock bindingGuard(_bindingLock);
    lockMaps();
    NVRMDisplaySurfaceHandle *dropDisplaySurf = _displaySurf;
    _displaySurf = nullptr;
    NVRMMemoryHandle *oldRm = _rmMem;
    if (!oldRm) {
        _retiring = false;
        unlockMaps();
        bindingGuard.unlock();
        if (dropDisplaySurf && _accel && _accel->getRmAdapter()) {
            nvrm_kpi_display_surface_destroy(_accel->getRmAdapter(), dropDisplaySurf);
        }
        return;
    }
    const uint64_t oldPagingVa = (_pagingMappedRm == oldRm) ? _pagingGpuVa : 0;
    const NVAccelerator::VramAllocation allocation {oldRm, _rmMemDesc, oldPagingVa, _rmSubOffset, _vramSlabIdx};
    NVAccelerator *accel = _accel;
    auto *ownerRes = _freeing ? nullptr : OSDynamicCast(NVResource, accelVidMemOwnerRes(this));
    _rmMem = nullptr;
    _pagingMappedRm = nullptr;
    _pagingGpuVa = 0;
    _rmSubOffset = 0;
    _vramSlabIdx = -1;
    _subAllocZeroed = false;
    memset(&_rmMemDesc, 0, sizeof(_rmMemDesc));
    if (ownerRes != nullptr) {
        ownerRes->markFullPageonRequired();
    }

    NVVramRetirement *record = _retirement;
    record->allocation = allocation;
    record->tag = _pagingTag;
    record->surface = dropDisplaySurf;
    record->count = _bindingCount;
    for (uint32_t i = 0; i < _bindingCount; ++i) {
        if (auto *map = _bindings[i].map) {
            map->_mappedGpuVa = 0;
            __atomic_store_n(&map->_boundVidObj, static_cast<NVVidMemory *>(nullptr), __ATOMIC_RELEASE);
            _bindings[i].map = nullptr;
        }
    }
    _bindingCount = 0;
    _bindings = nullptr;
    _retirement = nullptr;
    unlockMaps();
    bindingGuard.unlock();

    bool detached = true;
    if (!use) {
        accel->deferVram(record);
        NVAccelerator::GpuUse resumed(accel);
        if (resumed)
            accel->trimVram(true);
    } else {
        detached = accel->retireVram(record, !_freeing);
        if (!detached)
            NVGFX_LOG("NVVidMemory: quarantining storage after failed GPU retirement");
        else if (pooled)
            accel->trimVram(!_freeing);
    }
    lockMaps();
    _retiring = false;
    _bindingFault = !detached;
    unlockMaps();
}

uint64_t NVVidMemory::getPhysicalSegment(unsigned long long offset, unsigned long long *outLen) {
    lockMaps();
    const uint64_t logicalSize = getLogicalSizeBytes();
    uint64_t addr = 0;
    if (_rmMem && !_retiring && !isSubAllocated() && _rmMemDesc.bar1BusAddr && offset < logicalSize)
        addr = _rmMemDesc.bar1BusAddr + offset;
    if (outLen) {
        *outLen = addr ? logicalSize - offset : 0;
    }
    unlockMaps();
    return addr;
}

OSDefineMetaClassAndStructors(NVMemoryMap, super);

NVMemoryMap *NVMemoryMap::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    auto *m = OSTypeAlloc(NVMemoryMap);
    if (m == nullptr) {
        return nullptr;
    }
    m->_accel = accel;
    return m;
}

bool NVAccelerator::redirectIdleMappings(IOAccelMemory *source,
                                         IOAccelMemory *destination,
                                         bool publish,
                                         NVMappingSnapshot &snapshot) {
    if (!source || !destination || source == destination || !_mappingLock || !isAcceleratorLockedByCurrentThread()) {
        return false;
    }
    NVScopedLock guard(_mappingLock);
    if (_externalMapOperations != 0) {
        return false;
    }
    const int count = accelField<int16_t>(source, 0x5a);
    const int used = accelField<int16_t>(destination, 0x5a);
    const int capacity = accelField<int16_t>(destination, 0x58);
    if (count < 0 ||
        count > accelField<int16_t>(source, 0x58) ||
        used < 0 ||
        capacity < used ||
        count > capacity - used) {
        return false;
    }
    auto **maps = accelField<IOAccelMemoryMap **>(source, 0x50);
    if (count && (!maps || !accelField<IOAccelMemoryMap **>(destination, 0x50))) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        auto *map = OSDynamicCast(NVMemoryMap, maps[i]);
        if (!map ||
            map->_accel != this ||
            accelMemMapMemory(map) != source ||
            map->getPrepareCount() != 0 ||
            (accelMemMapFlags(map) & 0x64U) ||
            map->_mappedGpuVa ||
            map->_boundVidObj ||
            map->_rmMem ||
            map->_detachFailed) {
            return false;
        }
    }
    if (!snapshot.check(source, destination, count, used, publish)) {
        return false;
    }
    if (!publish) {
        return true;
    }
    // No PTE or destination-list allocation may fail after the first membership change.
    for (int i = count; i > 0; --i) {
        auto *map = static_cast<NVMemoryMap *>(maps[i - 1]);
        auto &flags = accelMemMapFlags(map);
        if (flags & 1U) {
            flags |= 2U;
        }
        map->IOAccelMemoryMap::redirect(destination);
        flags &= ~0x60U;
    }
    return true;
}

bool NVMemoryMap::init(IOGraphicsAccelerator2 *accel, IOAccelTask *task, IOAccelMemory *mem, unsigned int options) {
    NVExternalMapOperation guard(_accel);
    return super::init(accel, task, mem, options);
}

void NVMemoryMap::release() const {
    NVExternalMapOperation guard(_accel);
    super::release();
}

bool NVMemoryMap::prepare() {
    NVExternalMapOperation guard(_accel);
    if (!super::prepare()) {
        return false;
    }
    if (_updateFailed || _detachFailed) {
        // IOAccel clears the update request after the void callback, even if the rebind failed.
        accelMemMapFlags(this) |= 0x400U;
        super::complete();
        return false;
    }
    return true;
}

void NVMemoryMap::complete() {
    NVExternalMapOperation guard(_accel);
    super::complete();
}

bool NVMemoryMap::allocGPUVirtualAddress() {
    NVExternalMapOperation guard(_accel);
    return super::allocGPUVirtualAddress();
}

bool NVMemoryMap::reserveGPUVirtualAddress(unsigned long long address, unsigned long long length) {
    NVExternalMapOperation guard(_accel);
    return super::reserveGPUVirtualAddress(address, length);
}

void NVMemoryMap::freeGPUVirtualAddress() {
    NVExternalMapOperation guard(_accel);
    super::freeGPUVirtualAddress();
}

void NVMemoryMap::free() {
    NVExternalMapOperation guard(_accel);
    releaseFromGPUPageTable();
    _accel = nullptr;
    super::free();
}

bool NVMemoryMap::commitIntoGPUPageTable() {
    NVAccelerator::GpuUse use(_accel);
    if (!use)
        return false;
    NVExternalMapOperation guard(_accel);
    if (!_accel->getRmAdapter())
        return false;

    releaseFromGPUPageTable();
    if (_detachFailed) {
        return false;
    }
    _updateFailed = false;

    const uint64_t gpuVa = getGPUVirtualAddress();
    const uint64_t length = getLength();
    if (gpuVa == 0 || length == 0) {
        return false;
    }

    const IOAccelMemory *memObj = accelMemMapMemory(this);
    IOAccelTask *taskObj = accelMemMapTask(this);

    auto *nvTask = OSDynamicCast(NVTask, taskObj);
    NVRMVASpaceHandle *vas = (nvTask != nullptr) ? nvTask->getRmVASpace() : nullptr;

    if (auto *vidMem = OSDynamicCast(NVVidMemory, const_cast<IOAccelMemory *>(memObj))) {
        if (!vidMem->getRmMemory() && !vidMem->isBar1CpuVisible()) {
            (void)vidMem->wire();
        }
        return vidMem->bindTask(this, vas, gpuVa, length);
    }

    auto *adapter = _accel->getRmAdapter();
    auto *md = nvGetSysMemoryDescriptor(memObj);
    if (!md) {
        NVGFX_LOG("NVMemoryMap: missing backing descriptor (len=%llu)", length);
        return false;
    }
    const uint32_t sysImportFlags = nvSysMemoryImportFlags(memObj);
    // IOAccel can drop its own DMA command as soon as release_pte returns.
    NVRMMemoryHandle *rmMem = _accel->importDmaMemory(md, length, sysImportFlags);
    if (!rmMem) {
        NVGFX_LOG("NVMemoryMap: DMA import failed (len=%llu)", length);
        return false;
    }
    const uint64_t mappedBytes = length;

    uint64_t mappedVa = 0;
    const IOReturn mapRc = nvrm_kpi_map_gpu_va(adapter, vas, rmMem, gpuVa, 0, mappedBytes, 0, &mappedVa);
    if (mapRc != kIOReturnSuccess || mappedVa != gpuVa) {
        if (mappedVa)
            _detachFailed = nvrm_kpi_unmap_gpu_va_checked(adapter, vas, rmMem, mappedVa) != kIOReturnSuccess;
        NVGFX_LOG("NVMemoryMap: sysmem map_gpu_va failed (rc=0x%x len=%llu)", mapRc, mappedBytes);
        nvrm_kpi_free_memory(adapter, rmMem);
        return false;
    }

    _rmMem = rmMem;
    _boundVaspace = vas;
    _mappedGpuVa = mappedVa;
    return true;
}

void NVMemoryMap::releaseFromGPUPageTable() {
    NVExternalMapOperation guard(_accel);
    if (NVVidMemory *vm = __atomic_load_n(&_boundVidObj, __ATOMIC_ACQUIRE)) {
        _detachFailed = !vm->unbind(this);
    }
    auto *adapter = _accel ? _accel->getRmAdapter() : nullptr;
    if (_rmMem && adapter) {
        if (_mappedGpuVa &&
            nvrm_kpi_unmap_gpu_va_checked(adapter, _boundVaspace, _rmMem, _mappedGpuVa) != kIOReturnSuccess) {
            _detachFailed = true;
            NVGFX_LOG("NVMemoryMap: GPU unmap failed, retaining mapped storage");
        }
        nvrm_kpi_free_memory(adapter, _rmMem);
        _rmMem = nullptr;
        _boundVaspace = nullptr;
        _mappedGpuVa = 0;
    }
}

void NVMemoryMap::updateGPUPageTable() { _updateFailed = !commitIntoGPUPageTable(); }

bool NVMemoryMap::redirect(IOAccelMemory *newMem) {
    NVExternalMapOperation guard(_accel);
    if (!newMem) {
        return false;
    }
    uint32_t &mapFlags = accelMemMapFlags(this);
    const bool wasCommitted = ((mapFlags & 0x04U) != 0);
    const uint64_t savedGpuVa = getGPUVirtualAddress();

    if (wasCommitted) {
        release_pte();
    } else if (_mappedGpuVa != 0 || _boundVidObj != nullptr || _rmMem != nullptr) {
        releaseFromGPUPageTable();
    }

    if (_detachFailed) {
        return false;
    }
    // Preserve bit 1 (pinned VA) whenever bit 0 (VA allocated) is set so super::redirect() keeps the GPU VA.
    if ((mapFlags & 0x01U) != 0) {
        mapFlags |= 0x02U;
    }

    if (!super::redirect(newMem)) {
        return false;
    }

    // Clear skip-PTE bits so commit_pte()/release_pte() always update the GMMU page table.
    mapFlags &= ~0x60U;

    if (wasCommitted && savedGpuVa != 0) {
        if (!commit_pte()) {
            return false;
        }
    }
    return true;
}
