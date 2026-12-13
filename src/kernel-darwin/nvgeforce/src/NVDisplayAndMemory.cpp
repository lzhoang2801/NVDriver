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
#ifdef DEBUG
#include <pexpert/pexpert.h>
#endif

#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVCommandQueue.hpp"
#include "NVGeForce/NVEventMachine.hpp"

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
static constexpr size_t kAccelVidMemOwnerResOff = 0x38;
static constexpr size_t kAccelDevCacheSurfaceOff = 0x10;
static constexpr size_t kAccelNewResVendorOff = 0x68;
static constexpr size_t kAccelNewResLinShadowOff = 0x78;
static constexpr uint64_t kBigPageSizeBytes = 64ULL << 10;
static constexpr uint64_t kHugePageSizeBytes = 2ULL << 20;
static constexpr uint64_t kHugePageMask = kHugePageSizeBytes - 1ULL;

template <typename T> static inline T &accelField(void *obj, size_t off) {
    return *reinterpret_cast<T *>(static_cast<uint8_t *>(obj) + off);
}

template <typename T> static inline const T &accelField(const void *obj, size_t off) {
    return *reinterpret_cast<const T *>(static_cast<const uint8_t *>(obj) + off);
}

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

bool nvClassifyIOSurfaceForVram(const IOSurface *surface,
                                uint32_t smVersion,
                                uint32_t *outBpp,
                                uint32_t *outWidth,
                                uint32_t *outHeight,
                                uint32_t *outLinearPitch,
                                uint64_t *outLinearOffset) {
    (void)smVersion;
    if (surface == nullptr || surface->isSysMemOnly()) {
        return false;
    }
    // Single-plane IOSurfaces report planeCount 0 or 1; multi-planar YUV reports >= 2.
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

    const uint32_t gobsY = (height + 7U) >> 3;
    uint8_t ceilH = 0;
    while ((1U << ceilH) < gobsY && ceilH < 5U) {
        ++ceilH;
    }
    if (yLog2 > ceilH) {
        yLog2 = ceilH;
    }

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

    if (startByteOff > UINT64_MAX - byteLen) {
        return false;
    }
    const uint64_t baseOff = startByteOff & ~4095ULL;
    const uint64_t endOff = (startByteOff + byteLen + 4095ULL) & ~4095ULL;
    if (endOff <= baseOff) {
        return false;
    }
    const uint64_t pageCount64 = (endOff - baseOff) >> 12;
    if (pageCount64 == 0 || pageCount64 > (16ULL * 1024ULL * 1024ULL)) {
        return false;
    }
    const uint32_t pageCount = static_cast<uint32_t>(pageCount64);

    auto *pages = static_cast<uint64_t *>(IOMallocZero(sizeof(uint64_t) * pageCount));
    if (pages == nullptr) {
        return false;
    }

    auto *mutableMem = const_cast<IOAccelMemory *>(memObj);
    uint64_t offset = baseOff;
    uint32_t idx = 0;
    while (idx < pageCount) {
        unsigned long long segLen = 0;
        const uint64_t segPhys = mutableMem->getPhysicalSegment(offset, &segLen);
        if (segPhys == 0 || segLen < 4096ULL) {
            IOFree(pages, sizeof(uint64_t) * pageCount);
            return false;
        }
        uint64_t segPages = segLen >> 12;
        if (segPages == 0) {
            segPages = 1;
        }
        for (uint64_t p = 0; p < segPages && idx < pageCount; ++p) {
            pages[idx++] = (segPhys & ~4095ULL) + (p << 12);
            offset += 4096ULL;
        }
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

NVDisplayMachine *NVDisplayMachine::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init() on objects returned by new* factories.
    auto *dm = OSTypeAlloc(NVDisplayMachine);
    if (dm == nullptr) {
        return nullptr;
    }
    dm->_accel = accel;
    return dm;
}

void NVDisplayMachine::free() {
    _accel = nullptr;
    super::free();
}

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

__attribute__((noinline)) static bool unpackDisplayPipeGammaTable(IOAccelDisplayPipeGammaTable2 *gt,
                                                                  NVRMDisplayLutUpdate *outLut,
                                                                  uint16_t **outBuf,
                                                                  size_t *outBufBytes) {
    if (outLut == nullptr || outBuf == nullptr || outBufBytes == nullptr) {
        return false;
    }
    memset(outLut, 0, sizeof(*outLut));
    *outBuf = nullptr;
    *outBufBytes = 0;
    if (gt == nullptr) {
        outLut->enabled = 0U;
        return true;
    }
    const uint32_t count = gt->getTableCount();
    if (count == 0U) {
        outLut->enabled = 0U;
        return true;
    }
    if (count > 0x20000U) {
        return false;
    }
    const size_t bytes = sizeof(uint16_t) * 3U * static_cast<size_t>(count);
    auto *buf = static_cast<uint16_t *>(IOMalloc(bytes));
    if (buf == nullptr) {
        return false;
    }
    uint16_t *r = buf;
    uint16_t *g = buf + count;
    uint16_t *b = buf + (static_cast<size_t>(count) * 2U);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t rb = 0U;
        uint32_t gb = 0U;
        uint32_t bb = 0U;
        if (gt->readEntryBits(i, &rb, &gb, &bb)) {
            r[i] = f32BitsToUnorm16(rb);
            g[i] = f32BitsToUnorm16(gb);
            b[i] = f32BitsToUnorm16(bb);
        } else {
            IOFree(buf, bytes);
            return false;
        }
    }
    outLut->red = r;
    outLut->green = g;
    outLut->blue = b;
    outLut->entryCount = count;
    outLut->bitWidth = 16U;
    outLut->enabled = 1U;
    *outBuf = buf;
    *outBufBytes = bytes;
    return true;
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

__attribute__((noinline)) static IOReturn prepareDisplayLayerFlip(NVRMOpenAdapter *adapter,
                                                                  IOAccelDisplayPipeTransaction2 *txn,
                                                                  uint32_t planeIdx,
                                                                  IOAccelResource2 *planeRes,
                                                                  IOSurface *ioSurf,
                                                                  bool commit,
                                                                  bool tearing,
                                                                  const NVRMDisplayHeadInfo &headInfo,
                                                                  NVRMDisplayLayerFlip *outLayer,
                                                                  NVResource **outPinRes,
                                                                  NVRMDisplaySurfaceHandle **outPinSurf,
                                                                  NVVidMemory **outPrepared,
                                                                  bool *outUnwired) {
    *outPinRes = nullptr;
    *outPinSurf = nullptr;
    *outPrepared = nullptr;
    *outUnwired = false;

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
    desc.planeCount = 1U;
    desc.planePitches[0] = nvRes->getPitch();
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
            level.tiledRowStrideBytes != desc.planePitches[0]) {
            return kIOReturnUnsupported;
        }
        desc.blockLinear = 1U;
        desc.genericMemory = 1U;
        desc.log2GobsPerBlockY = level.yLog2;
    } else if (!nvRes->isFramebuffer() || ls != nullptr) {
        return kIOReturnUnsupported;
    } else {
        desc.pixelFormat = nvRes->framebufferFormat();
    }

    NVRMDisplayLayerFlip &layer = *outLayer;
    memset(&layer, 0, sizeof(layer));
    layer.enabled = 1U;
    layer.layerIndex = static_cast<uint8_t>(planeIdx);
    layer.blendMode = (planeIdx == 0U) ? NVRM_DISPLAY_BLEND_OPAQUE : NVRM_DISPLAY_BLEND_PREMULT_ALPHA;
    // NVKMS requires surfaceAlpha == 0 for opaque and per-pixel alpha blend modes.
    layer.surfaceAlpha = 0U;
    layer.minPresentInterval = tearing ? 0U : 1U;
    layer.tearing = tearing ? 1U : 0U;
    layer.inputLinear = (desc.pixelFormat == NVRM_DISPLAY_FMT_RF16GF16BF16AF16) ? 1U : 0U;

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
    if (sx < 0) {
        sx = 0;
    }
    if (sy < 0) {
        sy = 0;
    }
    if (sx > 65535) {
        sx = 65535;
    }
    if (sy > 65535) {
        sy = 65535;
    }
    if (sw > 65535) {
        sw = 65535;
    }
    if (sh > 65535) {
        sh = 65535;
    }
    layer.srcX = static_cast<uint16_t>(sx);
    layer.srcY = static_cast<uint16_t>(sy);
    layer.srcWidth = static_cast<uint16_t>(sw);
    layer.srcHeight = static_cast<uint16_t>(sh);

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
    if (dx < INT16_MIN) {
        dx = INT16_MIN;
    }
    if (dx > INT16_MAX) {
        dx = INT16_MAX;
    }
    if (dy < INT16_MIN) {
        dy = INT16_MIN;
    }
    if (dy > INT16_MAX) {
        dy = INT16_MAX;
    }
    if (dw > 65535) {
        dw = 65535;
    }
    if (dh > 65535) {
        dh = 65535;
    }
    layer.dstX = static_cast<int16_t>(dx);
    layer.dstY = static_cast<int16_t>(dy);
    layer.dstWidth = static_cast<uint16_t>(dw);
    layer.dstHeight = static_cast<uint16_t>(dh);
    if (layer.srcWidth == 0U || layer.srcHeight == 0U || layer.dstWidth == 0U || layer.dstHeight == 0U) {
        return kIOReturnBadArgument;
    }

    if (static_cast<uint32_t>(sx) + layer.srcWidth > width || static_cast<uint32_t>(sy) + layer.srcHeight > height) {
        return kIOReturnBadArgument;
    }
    if (!commit && vidMem->getRmMemory() == nullptr) {
        // Validation may precede the native transaction's prepare and page-in.
        *outUnwired = true;
        return kIOReturnSuccess;
    }
    if (commit && !nvRes->pinForDisplay(vidMem)) {
        return kIOReturnAborted;
    }
    NVRMDisplaySurfaceHandle *surf = vidMem->acquireDisplaySurface(adapter, desc);
    if (surf == nullptr) {
        if (commit) {
            nvRes->unpinForDisplay(vidMem);
        }
        return kIOReturnUnsupported;
    }
    nvRes->retain();
    *outPrepared = commit ? vidMem : nullptr;
    *outPinRes = nvRes;
    *outPinSurf = surf;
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
    _fb = fb;
    _pipeIndex = pipeIndex;
    _displayStampIndex = _accel->allocStampIndex(true);
    if (!super::init(accel, dm, fb, pipeIndex)) {
        if (_displayStampIndex >= 0) {
            _accel->freeStampIndex(_displayStampIndex);
            _displayStampIndex = -1;
        }
        IOLockFree(_flipLock);
        _flipLock = nullptr;
        _accel = nullptr;
        _fb = nullptr;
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
    int flag = 0;
    return PE_parse_boot_argn("-nvrmdbg", &flag, sizeof(flag));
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
            pin.res->unpinForDisplay(pin.prepared);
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
    const bool supported =
        _accel && _displayStampIndex >= 0 && __atomic_load_n(&_callbackRegistered, __ATOMIC_ACQUIRE) && _headIndex < 8U;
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

void NVDisplayPipe::destroyFramebufferResource(unsigned int bufferIndex, IOAccelResource2 *res) {
    (void)bufferIndex;
    (void)res;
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

    static constexpr uint64_t kDirtyTimestamp = 0x100ULL;
    uint64_t dirtyBits = txn->getTransactionDirtyBits();
    // A timestamp alone requests another presentation of the current primary IOSurface.
    if (dirtyBits == kDirtyTimestamp) {
        if (!txn->getPlaneResource(0U, 0U) || !txn->getPlaneIOSurface(0U, 0U)) {
            return kIOReturnUnsupported;
        }
        dirtyBits |= 1ULL;
    }

    // The secondary plane and vendor-specific color payloads cannot use the primary sampled LUT.
    static constexpr uint64_t kDirtyPlane1Gamma = 0x08ULL;
    static constexpr uint64_t kDirtyPreCscVid = 0x200ULL;
    static constexpr uint64_t kDirtyPostCscVid = 0x400ULL;
    if (dirtyBits & (kDirtyPlane1Gamma | kDirtyPreCscVid | kDirtyPostCscVid)) {
        return kIOReturnUnsupported;
    }

    auto *req = static_cast<NVRMDisplayFlipRequestEx *>(IOMallocZero(sizeof(NVRMDisplayFlipRequestEx)));
    if (req == nullptr) {
        return kIOReturnNoMemory;
    }

    static constexpr uint64_t kDirtyPlane0Gamma = 0x04ULL;
    static constexpr uint64_t kDirtyPipePreGamma = 0x20ULL;
    static constexpr uint64_t kDirtyPipeCsc = 0x40ULL;
    static constexpr uint64_t kDirtyPipePostGamma = 0x80ULL;
    static constexpr uint64_t kDirtyColorMask =
        kDirtyPlane0Gamma | kDirtyPipePreGamma | kDirtyPipeCsc | kDirtyPipePostGamma;

    const uint32_t opts = txn->getTransactionOptions();
    // Bit 0 is VSync; bit 5 is HSync. Allow tearing only when neither sync option is set.
    const bool tearing = ((opts & 0x1U) == 0U) && ((opts & 0x20U) == 0U);
    const bool hasColorDirty = ((dirtyBits & kDirtyColorMask) != 0ULL);

    NVDisplayScanoutPin newPins[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    bool layerUpdated[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    bool hasUnwiredLayer = false;
    IOReturn prepRc = kIOReturnSuccess;
    for (uint32_t p = 0; p < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++p) {
        // Unchanged planes may still reference the previous transaction's resources.
        if ((dirtyBits & (1ULL << p)) == 0ULL) {
            continue;
        }
        IOAccelResource2 *planeRes = txn->getPlaneResource(p, 0);
        IOSurface *ioSurf = txn->getPlaneIOSurface(p, 0);
        if (planeRes == nullptr) {
            if (p == 1U) {
                bool hadActiveOverlay = false;
                if (_flipLock != nullptr) {
                    IOLockLock(_flipLock);
                    hadActiveOverlay = (_activePins[1].surf != nullptr);
                    IOLockUnlock(_flipLock);
                }
                if (hadActiveOverlay) {
                    const uint32_t idx = req->layerCount++;
                    NVRMDisplayLayerFlip &layer = req->layers[idx];
                    layer.enabled = 0U;
                    layer.layerIndex = 1U;
                    layer.surface = nullptr;
                    layerUpdated[1] = true;
                }
                continue;
            }
            continue;
        }
        bool layerUnwired = false;
        prepRc = prepareDisplayLayerFlip(adapter,
                                         txn,
                                         p,
                                         planeRes,
                                         ioSurf,
                                         commit,
                                         tearing,
                                         headInfo,
                                         &req->layers[req->layerCount],
                                         &newPins[p].res,
                                         &newPins[p].surf,
                                         &newPins[p].prepared,
                                         &layerUnwired);
        if (prepRc != kIOReturnSuccess) {
            break;
        }
        if (layerUnwired) {
            memset(&req->layers[req->layerCount], 0, sizeof(req->layers[req->layerCount]));
            hasUnwiredLayer = true;
        } else {
            layerUpdated[p] = true;
            ++req->layerCount;
        }
    }

    if (prepRc != kIOReturnSuccess || (!commit && hasUnwiredLayer) || (req->layerCount == 0U && !hasColorDirty)) {
        for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            releaseScanoutPin(newPins[i]);
        }
        IOFree(req, sizeof(NVRMDisplayFlipRequestEx));
        return prepRc;
    }

    if ((dirtyBits & kDirtyPipeCsc) != 0ULL) {
        unpackDisplayPipeCscMatrix(txn, req);
    }

    uint16_t *preLutBuf = nullptr;
    size_t preLutBytes = 0;
    uint16_t *postLutBuf = nullptr;
    size_t postLutBytes = 0;
    if (commit && (dirtyBits & (kDirtyPipePreGamma | kDirtyPlane0Gamma))) {
        auto *table = (dirtyBits & kDirtyPipePreGamma) ? txn->getPipePreGammaTable() : txn->getPlaneGammaTable(0U);
        if (unpackDisplayPipeGammaTable(table, &req->preLut, &preLutBuf, &preLutBytes)) {
            req->hasPreLut = 1U;
        } else {
            prepRc = kIOReturnIOError;
        }
    }
    if (commit && prepRc == kIOReturnSuccess && (dirtyBits & kDirtyPipePostGamma)) {
        if (unpackDisplayPipeGammaTable(txn->getPipePostGammaTable(), &req->postLut, &postLutBuf, &postLutBytes)) {
            req->hasPostLut = 1U;
        } else {
            prepRc = kIOReturnIOError;
        }
    }
    if (!commit && req->layerCount == 0U && req->hasCscMatrix == 0U) {
        IOFree(req, sizeof(NVRMDisplayFlipRequestEx));
        return kIOReturnSuccess;
    }

    uint64_t flipSeq = 0ULL;
    req->headIndex = _headIndex;
    req->commit = commit ? 1U : 0U;
    req->outFlipSeq = &flipSeq;

    req->readerOwner = static_cast<OSObject *>(this);
    IOReturn rc = prepRc;
    if (commit && rc == kIOReturnSuccess) {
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
    if (postLutBuf != nullptr) {
        IOFree(postLutBuf, postLutBytes);
    }
    if (preLutBuf != nullptr) {
        IOFree(preLutBuf, preLutBytes);
    }

    if (commit && rc == kIOReturnSuccess) {
        {
            NVScopedLock guard(_flipLock);
            for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
                if (layerUpdated[i]) {
                    _retirePins[i] = _activePins[i];
                    _activePins[i] = newPins[i];
                }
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

IOReturn NVDisplayPipe::submitTransaction(IOAccelDisplayPipeTransaction2 *txn) { return super::submitTransaction(txn); }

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
    t->_isKernelTask = isKernel;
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
    if (map) {
        auto *mutMap = const_cast<IOAccelMemoryMap *>(map);
        const bool isFixed = (accelMemMapFlagsHi(map) & 0x40U) != 0;
        if (!isFixed) {
            const uint64_t len = map->getLength();
            uint64_t wantAlign = 0;
            // Align regardless of initial backing so sysmem <-> vidmem redirects preserve huge/big page alignment.
            if (len >= kHugePageSizeBytes && (len & kHugePageMask) == 0) {
                wantAlign = kHugePageSizeBytes;
            } else if (len >= kBigPageSizeBytes) {
                wantAlign = kBigPageSizeBytes;
            }
            if (wantAlign != 0) {
                uint64_t &alignField = accelMemMapAlign(mutMap);
                const uint64_t savedAlign = alignField;
                if (savedAlign < wantAlign) {
                    alignField = wantAlign;
                }
                const uint64_t addr = super::allocate(map);
                alignField = savedAlign;
                return addr;
            }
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

void NVResource::releaseBar1UserMapping() {
    _bar1UserVa = 0;
    OSSafeReleaseNULL(_bar1UserMap);
    OSSafeReleaseNULL(_bar1UserDesc);
    if (_bar1PinnedVidMem) {
        _bar1PinnedVidMem->complete();
        OSSafeReleaseNULL(_bar1PinnedVidMem);
    }
}

void NVResource::releaseStatusUserMapping() {
    _statusUserVa = 0;
    OSSafeReleaseNULL(_statusUserMap);
}

bool NVResource::isGpuBackedBySysmem(bool *outGpuCached) const {
    const IOAccelMemory *gpuMem = accelResMemory(this);
    const IOAccelSysMemory *sysMem = accelResSysMemory(this);
    const IOAccelMemory *active = gpuMem ? gpuMem : sysMem;
    if (!_fallenBackToSysMem && active && OSDynamicCast(NVVidMemory, const_cast<IOAccelMemory *>(active)) != nullptr) {
        if (outGpuCached) {
            *outGpuCached = false;
        }
        return false;
    }
    if (!active) {
        if (outGpuCached) {
            *outGpuCached = false;
        }
        return false;
    }
    if (outGpuCached) {
        *outGpuCached = (nvSysMemoryImportFlags(active) & NVRM_MEM_FLAG_GPU_CACHED) != 0;
    }
    return true;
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
    OSSafeReleaseNULL(_savedVidMem);
    _fallenBackToSysMem = false;
    if (_dirtyLock != nullptr) {
        IOLockFree(_dirtyLock);
        _dirtyLock = nullptr;
    }
    _accel = nullptr;
    super::free();
}

IOAccelResource2 *NVResource::resolveStorageResource(IOAccelResource2 *res) {
    IOAccelResource2 *cur = res;
    for (uint32_t depth = 0; cur && depth < 3U; ++depth) {
        const uint8_t resType = accelResType(cur);
        IOAccelResource2 *next = nullptr;
        if (resType == 0x82U) {
            next = accelResSurfaceStore(cur);
        } else if (resType == 0x04U) {
            next = accelResAliasParent(cur);
        } else if (resType == 0x01U) {
            next = accelResSubResParent(cur);
        } else {
            break;
        }
        if (!next || next == cur) {
            break;
        }
        cur = next;
    }
    return cur;
}

uint32_t NVResource::getLinearPitch() const {
    if (_linearShadowInfo != nullptr && _linearShadowInfo->levels[0].linearRowPitch != 0) {
        return _linearShadowInfo->levels[0].linearRowPitch;
    }
    return _pitch;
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
                                           kNVResFlagLinearShadow |
                                           kNVResFlagDepthZ16 |
                                           kNVResFlagDepthZ24S8 |
                                           kNVResFlagDepthZ32F |
                                           kNVResFlagDepthZ32FS8 |
                                           kNVResFlagStencilS8 |
                                           kNVResFlagStatusPage |
                                           kNVResFlagAppBar1;
            _nvResFlags = vendor[1] & userFlags;
            if ((_nvResFlags & kNVResFlagAppBar1) && _nvResFlags != (kNVResFlagBar1CpuVisible | kNVResFlagAppBar1)) {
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
        // BAR1 CPU-visible buffers are populated via MMIO before first prepare(); never zero-fill them.
        accelResFlags1(this) &= static_cast<uint8_t>(~0x08U);
    } else if ((accelResType(this) & 0x40U) != 0 && accelDevCacheSurface(this) == nullptr) {
        // Preserve IOSurface displayable non-evictable flags; allow other VRAM resources to fall back under pressure.
        accelResFlags0(this) |= 0x01U;
    }
    return true;
}

void *NVResource::getMemoryAllocParameter() { return reinterpret_cast<void *>(static_cast<uintptr_t>(_nvResFlags)); }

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
    if (!vidMem->getRmMemory()) {
        (void)vidMem->wire();
        if (!vidMem->getRmMemory() && _accel && !vidMem->isBar1CpuVisible()) {
            if (_accel->freeToPrepareMemory(vidMem)) {
                vidMem->complete();
            }
        }
    }
    if (!vidMem->getRmMemory()) {
        // A missing BAR1 mapping declines optional placement. The client releases this VA and retries in sysmem.
        // Other resources can still wire on first prepare after eviction.
        return true;
    }
    if ((_nvResFlags & kNVResFlagBar1CpuVisible) == 0) {
        // Request hardware CE zero-fill on first prepare() so fresh VRAM never exposes stale bytes.
        accelResFlags1(this) |= 0x08U;
        return true;
    }
    if (!shared) {
        return false;
    }
    task_t userTask = accelSharedTask(shared);
    if (!userTask || !vidMem->prepare()) {
        return false;
    }
    uint64_t mapLen = 0;
    const uint64_t bar1Phys = vidMem->getPhysicalSegment(0, &mapLen);
    if (!bar1Phys || !mapLen || mapLen < vidMem->getLength()) {
        vidMem->complete();
        return false;
    }
    IOMemoryDescriptor *desc = IOMemoryDescriptor::withPhysicalAddress(
        static_cast<IOPhysicalAddress>(bar1Phys), static_cast<IOByteCount>(vidMem->getLength()), kIODirectionInOut);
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
    vidMem->retain();
    _bar1PinnedVidMem = vidMem;
    accelResFlags1(this) &= static_cast<uint8_t>(~0x08U);
    _bar1UserDesc = desc;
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

void NVResource::gatherResourceEvents(IOAccelEvent *outEv) const { gatherPriorEvents(outEv); }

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
                d.linearToTiled = linearToTiled ? 1U : 0U;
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
        d.linearToTiled = linearToTiled ? 1U : 0U;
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
    _dirtyFull = true;
}

void NVResource::dirtyBufferRange(unsigned int offset, unsigned int length) {
    dirtyBufferRange(static_cast<unsigned long long>(offset), static_cast<unsigned long long>(length));
}

void NVResource::dirtyBufferRange(unsigned long long offset, unsigned long long length) {
    if (length == 0) {
        return;
    }
    if (_fallenBackToSysMem && !_linearShadowInfo) {
        return;
    }
    const uint64_t start = static_cast<uint64_t>(offset);
    const uint64_t end =
        (static_cast<uint64_t>(length) > UINT64_MAX - start) ? UINT64_MAX : (start + static_cast<uint64_t>(length));

    {
        NVScopedLock dirtyGuard(_dirtyLock);
        if (!_dirtyFull) {
            NVDirtyRange tmp[kMaxDirtyRanges + 1U];
            uint32_t pos = 0;
            while (pos < _dirtyRangeCount && _dirtyRanges[pos].start < start) {
                tmp[pos] = _dirtyRanges[pos];
                ++pos;
            }
            tmp[pos].start = start;
            tmp[pos].end = end;
            for (uint32_t i = pos; i < _dirtyRangeCount; ++i) {
                tmp[i + 1U] = _dirtyRanges[i];
            }
            uint32_t total = _dirtyRangeCount + 1U;

            uint32_t out = 0;
            for (uint32_t i = 0; i < total; ++i) {
                if (out > 0 && tmp[i].start <= tmp[out - 1U].end) {
                    if (tmp[i].end > tmp[out - 1U].end) {
                        tmp[out - 1U].end = tmp[i].end;
                    }
                } else {
                    tmp[out++] = tmp[i];
                }
            }
            if (out > kMaxDirtyRanges) {
                uint32_t bestIdx = 0;
                uint64_t bestGap = UINT64_MAX;
                for (uint32_t i = 0; i + 1U < out; ++i) {
                    const uint64_t gap = tmp[i + 1U].start - tmp[i].end;
                    if (gap < bestGap) {
                        bestGap = gap;
                        bestIdx = i;
                    }
                }
                tmp[bestIdx].end = tmp[bestIdx + 1U].end;
                for (uint32_t i = bestIdx + 1U; i + 1U < out; ++i) {
                    tmp[i] = tmp[i + 1U];
                }
                --out;
            }
            _dirtyRangeCount = out;
            for (uint32_t i = 0; i < out; ++i) {
                _dirtyRanges[i] = tmp[i];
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
        if (rectOverflowsU16) {
            _dirtyFull = true;
            _dirtyTexRectCount = 0;
        } else if (!_dirtyFull) {
            const uint16_t slice = static_cast<uint16_t>(rawSlice);
            const uint16_t level = static_cast<uint16_t>(rawLevel);
            const uint16_t x = static_cast<uint16_t>(rawX);
            const uint16_t y = static_cast<uint16_t>(rawY);
            const uint16_t w = static_cast<uint16_t>(rawW);
            const uint16_t h = static_cast<uint16_t>(rawH);
            bool merged = false;
            for (uint32_t i = 0; i < _dirtyTexRectCount; ++i) {
                NVDirtyTexRect &e = _dirtyTexRects[i];
                if (e.slice == slice && e.level == level) {
                    const uint32_t minX = (rawX < e.x) ? rawX : static_cast<uint32_t>(e.x);
                    const uint32_t minY = (rawY < e.y) ? rawY : static_cast<uint32_t>(e.y);
                    const uint32_t maxX = ((rawX + rawW) > (static_cast<uint32_t>(e.x) + e.w))
                                              ? (rawX + rawW)
                                              : (static_cast<uint32_t>(e.x) + e.w);
                    const uint32_t maxY = ((rawY + rawH) > (static_cast<uint32_t>(e.y) + e.h))
                                              ? (rawY + rawH)
                                              : (static_cast<uint32_t>(e.y) + e.h);
                    const uint32_t mergedW = maxX - minX;
                    const uint32_t mergedH = maxY - minY;
                    if (minX > UINT16_MAX || minY > UINT16_MAX || mergedW > UINT16_MAX || mergedH > UINT16_MAX) {
                        _dirtyFull = true;
                        _dirtyTexRectCount = 0;
                    } else {
                        e.x = static_cast<uint16_t>(minX);
                        e.y = static_cast<uint16_t>(minY);
                        e.w = static_cast<uint16_t>(mergedW);
                        e.h = static_cast<uint16_t>(mergedH);
                    }
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                if (_dirtyTexRectCount < kMaxDirtyTexRects) {
                    NVDirtyTexRect &dst = _dirtyTexRects[_dirtyTexRectCount++];
                    dst.slice = slice;
                    dst.level = level;
                    dst.x = x;
                    dst.y = y;
                    dst.w = w;
                    dst.h = h;
                } else {
                    _dirtyFull = true;
                    _dirtyTexRectCount = 0;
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
    bool hasSubZeroEv = false;
    IOAccelEvent subZeroEv {};
    if (vidMem->consumeSubAllocZeroEvent(&hasSubZeroEv, &subZeroEv)) {
        if (hasSubZeroEv && _accel->getEventMachine() && !_accel->getEventMachine()->testEvent(&subZeroEv)) {
            if (ev) {
                _accel->getEventMachine()->mergeEvent(&subZeroEv, ev);
            }
            recordPagingEventOnResource(&subZeroEv);
        }
        return;
    }
    NVRMMemoryHandle *rmMem = vidMem->retainRmMemory();
    const uint64_t len = vidMem->getLength();
    if (!rmMem || len == 0) {
        if (rmMem) {
            nvrm_kpi_release_memory(_accel->getRmAdapter(), rmMem);
        }
        return;
    }
    bool skipZero = false;
    {
        IOAccelSysMemory *sysMem = accelResSysMemory(this);
        NVScopedLock dirtyGuard(_dirtyLock);
        if (!_fullPageonRequired) {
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
    if (_accel->submitPagingZero(vidMem, rmMem, len, &waitEv, ev)) {
        if (ev) {
            recordPagingEventOnResource(ev);
        }
    }
    nvrm_kpi_release_memory(_accel->getRmAdapter(), rmMem);
}

void NVResource::pageoff(IOAccelEvent *ev, bool inLinear, bool *outDidPageoff, unsigned long long ktraceId) {
    (void)inLinear;
    (void)ktraceId;
    if (outDidPageoff) {
        *outDidPageoff = false;
    }
    if (!_accel) {
        return;
    }
    IOAccelMemory *gpuMem = accelResMemory(this);
    IOAccelSysMemory *sysMem = accelResSysMemory(this);
    if (!gpuMem || !sysMem || gpuMem == sysMem) {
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
    if (_linearShadowInfo) {
        NVPagingTexBlitDesc *blits = nullptr;
        uint32_t blitCount = 0;
        if (buildLinearShadowBlits(false, false, 0, 0, 0, 0, 0, 0, 0, &blits, &blitCount)) {
            ok = _accel->submitPagingCopyTexture(sysMem, gpuMem, vidRm, blits, blitCount, false, &waitEv, ev);
            IOFree(blits, sizeof(NVPagingTexBlitDesc) * blitCount);
            if (ok && outDidPageoff) {
                *outDidPageoff = true;
            }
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
    if (ok && ev) {
        recordPagingEventOnResource(ev);
    }
    if (vidRm) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), vidRm);
    }
}

void NVResource::pageoff(IOAccelEvent *ev, bool inLinear, bool *outDidPageoff) {
    pageoff(ev, inLinear, outDidPageoff, 0ULL);
}

__attribute__((noinline)) bool NVResource::snapshotAndBuildPageonTexBlits(NVPagingTexBlitDesc **outBlits,
                                                                          uint32_t *outCount) {
    NVDirtyTexRect snapRects[kMaxDirtyTexRects] {};
    uint32_t snapRectCount = 0;
    bool snapDirtyFull = false;
    bool snapFullReq = false;
    {
        NVScopedLock dirtyGuard(_dirtyLock);
        snapRectCount = _dirtyTexRectCount;
        for (uint32_t i = 0; i < snapRectCount; ++i) {
            snapRects[i] = _dirtyTexRects[i];
        }
        snapDirtyFull = _dirtyFull;
        snapFullReq = _fullPageonRequired;
        clearDirtyStateLocked();
    }
    const bool useSparse = !snapFullReq && !snapDirtyFull && snapRectCount > 0;
    return useSparse ? buildDirtyTexRectBlitsFrom(true, snapRects, snapRectCount, outBlits, outCount)
                     : buildLinearShadowBlits(true, false, 0, 0, 0, 0, 0, 0, 0, outBlits, outCount);
}

__attribute__((noinline)) bool NVResource::pageonSparseLinear(IOAccelSysMemory *sysMem,
                                                              IOAccelMemory *gpuMem,
                                                              NVRMMemoryHandle *vidRm,
                                                              uint64_t maxLen,
                                                              const IOAccelEvent *waitEv,
                                                              IOAccelEvent *ev) {
    NVPagingLinearCopyRange copyRanges[kMaxDirtyRanges];
    uint32_t copyCount = 0;
    bool doFull = false;
    {
        NVScopedLock dirtyGuard(_dirtyLock);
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
        clearDirtyStateLocked();
    }
    if (doFull) {
        return _accel->submitPagingCopyLinear(sysMem, nullptr, 0, gpuMem, vidRm, 0, maxLen, waitEv, ev);
    }
    if (copyCount == 0) {
        return true;
    }
    return _accel->submitPagingCopyLinearMulti(sysMem, nullptr, gpuMem, vidRm, copyRanges, copyCount, waitEv, ev);
}

void NVResource::pageon(IOAccelEvent *ev, bool fromLinear, unsigned long long ktraceId) {
    (void)fromLinear;
    (void)ktraceId;
    if (!_accel) {
        return;
    }
    IOAccelMemory *gpuMem = accelResMemory(this);
    IOAccelSysMemory *sysMem = accelResSysMemory(this);
    if (!gpuMem || !sysMem || gpuMem == sysMem) {
        NVScopedLock dirtyGuard(_dirtyLock);
        clearDirtyStateLocked();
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
    if (_linearShadowInfo) {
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
        bool trySparse = false;
        {
            NVScopedLock dirtyGuard(_dirtyLock);
            if (!_fullPageonRequired && !_dirtyFull && _dirtyRangeCount > 0 && maxLen > 0) {
                trySparse = true;
            } else {
                clearDirtyStateLocked();
            }
        }
        if (trySparse) {
            ok = pageonSparseLinear(sysMem, gpuMem, vidRm, maxLen, &waitEv, ev);
        } else if (maxLen > 0) {
            ok = _accel->submitPagingCopyLinear(sysMem, nullptr, 0, gpuMem, vidRm, 0, maxLen, &waitEv, ev);
        }
    }
    if (ok) {
        accelResDirtyStart(this) = 0;
        accelResDirtyEnd(this) = 0;
        if (ev) {
            recordPagingEventOnResource(ev);
        }
    } else {
        markFullPageonRequired();
    }
    if (vidRm) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), vidRm);
    }
}

void NVResource::pageon(IOAccelEvent *ev, bool fromLinear) { pageon(ev, fromLinear, 0ULL); }

void NVResource::unload() {
    super::unload();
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
    NVPagingLinearCopyRange cleanRanges[kMaxDirtyRanges + 1U];
    uint32_t cleanCount = 0;
    bool skipFullCopy = false;
    bool copyFull = false;
    {
        NVScopedLock dirtyGuard(_dirtyLock);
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
        copyOk =
            _accel->submitPagingCopyLinearMulti(vidMem, vidRm, fbSys, nullptr, cleanRanges, cleanCount, waitEv, copyEv);
    } else {
        return true;
    }
    if (copyOk) {
        recordPagingEventOnResource(copyEv);
    }
    return copyOk;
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
    if (_nvResFlags & kNVResFlagBar1CpuVisible) {
        return false;
    }
    NVMappingSnapshot snapshot;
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

    NVRMMemoryHandle *vidRm = vidMem->retainRmMemory();
    bool copyOk = true;
    bool needUnwireVidMem = false;
    bool copiedFromLinearShadow = false;
    IOAccelEvent waitEv {};
    IOAccelEvent copyEv {};
    if (vidRm && _accel) {
        needUnwireVidMem = true;
        const uint64_t vidLen = vidMem->getLength();
        const uint64_t fbLen = fbSys->getLength();
        const uint64_t copyLen = (vidLen < fbLen) ? vidLen : fbLen;
        if (copyLen > 0) {
            // Respect sysValid/vidValid and pending CPU dirty ranges so stale VRAM never clobbers CPU writes.
            bool hasValidVid = true;
            if (!_linearShadowInfo) {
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
                if (_accel->getEventMachine()) {
                    _accel->getEventMachine()->initEvent(&copyEv);
                }
                if (!_linearShadowInfo) {
                    copyOk = fallbackCopyLinearFromVram(vidMem, vidRm, fbSys, copyLen, &waitEv, &copyEv);
                } else {
                    copyOk =
                        _accel->submitPagingCopyLinear(vidMem, vidRm, 0, fbSys, nullptr, 0, copyLen, &waitEv, &copyEv);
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
    } else if (_linearShadowInfo) {
        if (vidRm && _accel) {
            nvrm_kpi_release_memory(_accel->getRmAdapter(), vidRm);
        }
        IOAccelSysMemory *linearSys = accelResSysMemory(this);
        if (linearSys && _accel) {
            NVPagingTexBlitDesc *blits = nullptr;
            uint32_t blitCount = 0;
            if (buildLinearShadowBlits(true, false, 0, 0, 0, 0, 0, 0, 0, &blits, &blitCount)) {
                gatherPriorEvents(&waitEv);
                if (_accel->getEventMachine()) {
                    _accel->getEventMachine()->initEvent(&copyEv);
                }
                copyOk = _accel->submitPagingCopyTexture(
                    linearSys, fbSys, nullptr, blits, blitCount, true, &waitEv, &copyEv);
                if (copyOk) {
                    recordPagingEventOnResource(&copyEv);
                    copiedFromLinearShadow = true;
                }
                IOFree(blits, sizeof(NVPagingTexBlitDesc) * blitCount);
                if (!copyOk) {
                    fbSys->release();
                    return false;
                }
            }
        }
    } else if (vidRm && _accel) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), vidRm);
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

    bool keepLinearDirty = false;
    if (_linearShadowInfo) {
        NVScopedLock dirtyGuard(_dirtyLock);
        if (copiedFromLinearShadow) {
            clearDirtyStateLocked();
        } else {
            keepLinearDirty = hasPendingLinearShadowDirtyLocked();
        }
    }

    if (uint8_t *rw = accelResSharedRw(this)) {
        if (keepLinearDirty) {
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
    if (accelResPrepCount(this) != 0) {
        return false;
    }
    const uint64_t needBytes = _savedVidMem->getLength();
    if (needBytes == 0 || !_accel->canAdmitVramAllocation(needBytes)) {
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
    IOAccelEvent promEv {};
    gatherPriorEvents(&waitEv);
    if (_accel->getEventMachine()) {
        _accel->getEventMachine()->initEvent(&promEv);
    }
    if (copyLen > 0) {
        if (!_accel->submitPagingCopyLinear(curSys, nullptr, 0, target, savedRm, 0, copyLen, &waitEv, &promEv)) {
            nvrm_kpi_release_memory(_accel->getRmAdapter(), savedRm);
            target->unwire();
            return false;
        }
    }
    nvrm_kpi_release_memory(_accel->getRmAdapter(), savedRm);

    if (accelResMemory(this) != curSys ||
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

    bool hasPendingLinearDirty = false;
    {
        NVScopedLock dirtyGuard(_dirtyLock);
        hasPendingLinearDirty = hasPendingLinearShadowDirtyLocked();
        if (!hasPendingLinearDirty) {
            clearDirtyStateLocked();
        }
    }

    if (uint8_t *rw = accelResSharedRw(this)) {
        uint32_t faces = accelResNumFaces(this);
        if (faces == 0 || faces > 6U) {
            faces = 1U;
        }
        auto *vidValid = reinterpret_cast<uint16_t *>(rw + 0x0CU);
        for (uint32_t f = 0; f < faces; ++f) {
            vidValid[f] |= 0xFFFFU;
        }
        if (hasPendingLinearDirty) {
            rw[0x1CU] |= 0x01U;
        } else {
            rw[0x1CU] &= static_cast<uint8_t>(~0x01U);
        }
    }
    if (copyLen > 0) {
        recordPagingEventOnResource(&promEv);
    }
    if (auto *nvSysCur = OSDynamicCast(NVSysMemory, curSys)) {
        _accel->finishSysPagingPromotion(nvSysCur, accelResSysMemory(this));
    }
    curSys->release();
    return true;
}

bool NVResource::prepare() {
    if ((_nvResFlags & kNVResFlagBar1CpuVisible) && !_bar1PinnedVidMem) {
        return false;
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
            bool stillDirty = false;
            {
                NVScopedLock dirtyGuard(_dirtyLock);
                stillDirty = hasPendingLinearShadowDirtyLocked();
            }
            if (!stillDirty) {
                if (uint8_t *rw = accelResSharedRw(this)) {
                    rw[0x1CU] &= static_cast<uint8_t>(~0x01U);
                }
            }
        }
    }
    return super::prepare();
}

void NVResource::complete() { super::complete(); }

bool NVResource::syncResourceAsync(uint32_t op,
                                   uint32_t flags,
                                   uint32_t slice,
                                   uint32_t level,
                                   uint32_t zDepth,
                                   uint64_t offset,
                                   uint64_t length,
                                   const IOAccelEvent *waitEv,
                                   IOAccelEvent *outEv) {
    if (!_accel) {
        return false;
    }
    IOAccelSysMemory *sysMem = accelResSysMemory(this);
    IOAccelMemory *gpuMem = accelResMemory(this);
    if (!sysMem || !gpuMem) {
        return false;
    }
    if (gpuMem == sysMem) {
        // Fallback buffer/heap already shares +0x80 sysmem directly with CPU.
        return false;
    }

    auto *vidMem = OSDynamicCast(NVVidMemory, gpuMem);
    NVRMMemoryHandle *gpuVidRm = (vidMem != nullptr) ? vidMem->retainRmMemory() : nullptr;
    if (vidMem != nullptr && gpuVidRm == nullptr) {
        return false;
    }

    const bool toVid = (op == kNVSyncOpSysToVid);
    bool isFullSync = false;
    uint64_t syncedEnd = 0;
    bool ok = false;
    if (_linearShadowInfo != nullptr) {
        const bool single = (flags & kNVSyncFlagSliceLevel) != 0;
        const uint32_t subX = single ? static_cast<uint32_t>(offset & 0xFFFFFFFFULL) : 0U;
        const uint32_t subY = single ? static_cast<uint32_t>(offset >> 32) : 0U;
        const uint32_t subW = single ? static_cast<uint32_t>(length & 0xFFFFFFFFULL) : 0U;
        const uint32_t subH = single ? static_cast<uint32_t>(length >> 32) : 0U;
        isFullSync = !single;
        NVPagingTexBlitDesc *blits = nullptr;
        uint32_t blitCount = 0;
        if (buildLinearShadowBlits(toVid, single, slice, level, subX, subY, subW, subH, zDepth, &blits, &blitCount)) {
            ok = _accel->submitPagingCopyTexture(sysMem, gpuMem, gpuVidRm, blits, blitCount, toVid, waitEv, outEv);
            IOFree(blits, sizeof(NVPagingTexBlitDesc) * blitCount);
        }
    } else {
        const uint64_t sysLen = sysMem->getLength();
        const uint64_t gpuLen = gpuMem->getLength();
        const uint64_t maxLen = (sysLen < gpuLen) ? sysLen : gpuLen;
        if (offset >= maxLen) {
            if (gpuVidRm != nullptr) {
                nvrm_kpi_release_memory(_accel->getRmAdapter(), gpuVidRm);
            }
            return false;
        }
        uint64_t copyLen = (length != 0) ? length : (maxLen - offset);
        if (copyLen > maxLen - offset) {
            copyLen = maxLen - offset;
        }
        syncedEnd = offset + copyLen;
        isFullSync = (offset == 0 && copyLen >= maxLen);
        if (copyLen > 0) {
            if (toVid) {
                ok = _accel->submitPagingCopyLinear(
                    sysMem, nullptr, offset, gpuMem, gpuVidRm, offset, copyLen, waitEv, outEv);
            } else {
                ok = _accel->submitPagingCopyLinear(
                    gpuMem, gpuVidRm, offset, sysMem, nullptr, offset, copyLen, waitEv, outEv);
            }
        }
    }

    if (ok) {
        if (toVid) {
            NVScopedLock dirtyGuard(_dirtyLock);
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
            } else if (_linearShadowInfo &&
                       !_dirtyFull &&
                       _dirtyTexRectCount > 0 &&
                       (flags & kNVSyncFlagSliceLevel) != 0) {
                const uint32_t subX = static_cast<uint32_t>(offset & 0xFFFFFFFFULL);
                const uint32_t subY = static_cast<uint32_t>(offset >> 32);
                const uint32_t subW = static_cast<uint32_t>(length & 0xFFFFFFFFULL);
                const uint32_t subH = static_cast<uint32_t>(length >> 32);
                uint32_t dstIdx = 0;
                for (uint32_t i = 0; i < _dirtyTexRectCount; ++i) {
                    const NVDirtyTexRect &r = _dirtyTexRects[i];
                    const bool covered =
                        (r.slice == slice &&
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
        if (outEv) {
            recordPagingEventOnResource(outEv);
        }
    }
    if (gpuVidRm != nullptr) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), gpuVidRm);
    }
    return ok;
}

void NVResource::sharedRelease(IOAccelShared2 *shared) {
    // Unmap user BAR1/status VA and unpin any LRU paging cache refs immediately on client teardown.
    releaseSysPagingMappings();
    releaseBar1UserMapping();
    releaseStatusUserMapping();
    super::sharedRelease(shared);
}

bool NVResource::getResourceInfo(IOAccelGetResourceInfoReturnData *out, unsigned int *outSize) {
    const uint8_t resType = accelResType(this);
    if (resType == 0x04U) {
        return super::getResourceInfo(out, outSize);
    }
    if (resType == 0x82U) {
        IOAccelResource2 *backing = resolveStorageResource(this);
        if (backing && backing != this) {
            if (auto *nvBacking = OSDynamicCast(NVResource, backing)) {
                return nvBacking->getResourceInfo(out, outSize);
            }
        }
    }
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

    auto *vidMem = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (!vidMem && _savedVidMem) {
        vidMem = _savedVidMem;
    }
    if (vidMem != nullptr) {
        info.flags |= kNVResInfoFlagVram;
        if (vidMem->getRmMemory() != nullptr) {
            info.sizeBytes = vidMem->getLogicalSizeBytes();
            info.pteKind = vidMem->getPteKind();
            if (vidMem->isCompressed()) {
                info.flags |= kNVResInfoFlagCompressed;
            }
        } else {
            info.sizeBytes = vidMem->getLength();
            if ((_nvResFlags & kNVResFlagCompressed) != 0) {
                info.flags |= kNVResInfoFlagCompressed;
            }
        }
    }
    if (_linearShadowInfo != nullptr) {
        info.flags |= kNVResInfoFlagBlockLinear;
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
    const uint32_t smVersion = (_accel != nullptr) ? _accel->getGpuInfo().smVersion : 75U;
    const bool isBlackwellB = (_accel != nullptr && _accel->getGpuInfo().classes.clsCopy >= 0xCAB5U);
    if (_accel != nullptr && nvClassifyIOSurfaceForVram(surf, smVersion, &bpp, &w, &h, &linPitch, &linOff)) {
        uint8_t yLog2 = 0, bwGobKind = 0;
        uint32_t tiledRowStride = 0;
        uint64_t rawBytes = 0;
        computeBlockLinear2DLayout(isBlackwellB, w, h, bpp, &yLog2, &bwGobKind, &tiledRowStride, &rawBytes, &vramBytes);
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
            _nvResFlags = kNVResFlagLinearShadow | kNVResFlagBlockLinear;
            uint32_t format = 0;
            if (surf->isDisplayable() &&
                linOff == 0 &&
                translateIOSurfacePixelFormat(surf->getPixelFormat(), &format)) {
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
    if (_apertureDesc != nullptr) {
        return true;
    }
    auto *vidMem = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (!vidMem || !vidMem->isBar1CpuVisible() || !vidMem->prepare()) {
        return false;
    }
    uint64_t length = 0;
    const uint64_t address = vidMem->getPhysicalSegment(0, &length);
    if (address && length >= vidMem->getLength() && vidMem->getLength()) {
        _apertureDesc = IOMemoryDescriptor::withPhysicalAddress(address, vidMem->getLength(), kIODirectionInOut);
    }
    if (!_apertureDesc) {
        vidMem->complete();
        return false;
    }
    vidMem->retain();
    _apertureVidMem = vidMem;
    return true;
}

void NVResource::removeFromAperture() {
    OSSafeReleaseNULL(_apertureDesc);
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
    m->_accel = accel;
    return m;
}

void NVSysMemory::releasePagingMapping(bool closeCache) {
    if (_accel != nullptr) {
        _accel->evictSysPagingCacheEntry(this, closeCache);
    }
}

uint32_t NVSysMemory::bumpPagingTouchCount() { return __atomic_add_fetch(&_pagingTouchCount, 1U, __ATOMIC_RELAXED); }

IOReturn NVSysMemory::setPurgeable(unsigned int state, unsigned int *outPrev) {
    if (state == kIOMemoryPurgeableKeepCurrent) {
        return super::setPurgeable(state, outPrev);
    }
    if (state != kIOMemoryPurgeableNonVolatile) {
        releasePagingMapping(true);
    }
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
    if (m->_mapLock == nullptr) {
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

void NVVidMemory::unwire() {
    // Eviction borrows the object until list removal. free() already owns final teardown.
    if (_freeing) {
        super::unwire();
        return;
    }
    {
        NVScopedLock guard(_mapLock);
        if (_displayPinCount || _unwiring) {
            return;
        }
        _unwiring = true;
    }
    retain();
    super::unwire();
    {
        NVScopedLock guard(_mapLock);
        _unwiring = false;
    }
    release();
}

void NVVidMemory::free() {
    _freeing = true;
    deallocPhysical();
    IOLock *mapLock = _mapLock;
    _accel = nullptr;
    super::free();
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

void NVVidMemory::attachMapLocked(NVMemoryMap *map) {
    if (map == nullptr || map->_vidMemPrev != nullptr || map->_vidMemNext != nullptr || _boundMapsHead == map) {
        return;
    }
    map->_vidMemPrev = nullptr;
    map->_vidMemNext = _boundMapsHead;
    if (_boundMapsHead != nullptr) {
        _boundMapsHead->_vidMemPrev = map;
    }
    _boundMapsHead = map;
}

void NVVidMemory::detachMapLocked(NVMemoryMap *map) {
    if (map == nullptr) {
        return;
    }
    if (map->_vidMemPrev != nullptr) {
        map->_vidMemPrev->_vidMemNext = map->_vidMemNext;
    } else if (_boundMapsHead == map) {
        _boundMapsHead = map->_vidMemNext;
    }
    if (map->_vidMemNext != nullptr) {
        map->_vidMemNext->_vidMemPrev = map->_vidMemPrev;
    }
    map->_vidMemPrev = nullptr;
    map->_vidMemNext = nullptr;
}

bool NVVidMemory::matchForReuse(void *priv, unsigned long long size) {
    if (isBar1CpuVisible() || !super::matchForReuse(priv, size)) {
        return false;
    }
    const uint32_t wantFlags = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(priv));
    NVScopedLock guard(_mapLock);
    return !_displayPinCount && !_unwiring && _nvResFlags == wantFlags;
}

IOReturn NVVidMemory::setPurgeable(unsigned int state, unsigned int *outPrev) {
    if (isBar1CpuVisible()) {
        if (outPrev) {
            *outPrev = 2U;
        }
        return kIOReturnSuccess;
    }
    const IOReturn rc = super::setPurgeable(state, outPrev);
    if (rc != kIOReturnSuccess) {
        return rc;
    }
    // State 2 = NonVolatile: eagerly re-wire purged VRAM, evicting idle VRAM if needed.
    if (state == 2U && _rmMem == nullptr) {
        (void)wire();
        if (_rmMem == nullptr && _accel != nullptr) {
            if (_accel->freeToPrepareMemory(this)) {
                complete();
            }
        }
    }
    return rc;
}

bool NVVidMemory::allocPhysical() {
    lockMaps();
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

    static constexpr uint32_t kNonSubAllocFlags = kNVResFlagBar1CpuVisible |
                                                  kNVResFlagCompressed |
                                                  kNVResFlagLinearShadow |
                                                  kNVResFlagDepthZ16 |
                                                  kNVResFlagDepthZ24S8 |
                                                  kNVResFlagDepthZ32F |
                                                  kNVResFlagDepthZ32FS8 |
                                                  kNVResFlagStencilS8 |
                                                  kNVResFlagBlockLinear |
                                                  kNVResFlagScanout;
    if ((resFlags & kNonSubAllocFlags) == 0 && len <= NVAccelerator::kVramSubAllocMaxBytes) {
        NVRMMemoryHandle *slabRm = nullptr;
        NVRMMemoryDesc slabDesc {};
        uint64_t subOffset = 0;
        uint64_t subSize = 0;
        int32_t slabIdx = -1;
        uint64_t slabPagingVa = 0;
        bool hasZeroEv = false;
        IOAccelEvent zeroEv {};
        if (accel->allocVramSubAlloc(
                len, &slabRm, &slabDesc, &subOffset, &subSize, &slabIdx, &slabPagingVa, &hasZeroEv, &zeroEv)) {
            lockMaps();
            if (_rmMem != nullptr) {
                unlockMaps();
                nvrm_kpi_release_memory(accel->getRmAdapter(), slabRm);
                accel->freeVramSubAlloc(slabIdx, subOffset, subSize);
                return true;
            }
            _rmMem = slabRm;
            _rmMemDesc = slabDesc;
            _rmSubOffset = subOffset;
            _rmSubSize = subSize;
            _vramSlabIdx = slabIdx;
            _pagingGpuVa = (slabPagingVa != 0) ? (slabPagingVa + subOffset) : 0ULL;
            _pagingMappedRm = slabRm;
            _subAllocZeroed = true;
            _subAllocHasEv = hasZeroEv;
            _subAllocZeroEv = zeroEv;
            unlockMaps();
            return true;
        }
    }

    if (!accel->canAdmitVramAllocation(len)) {
        return false;
    }
    uint32_t allocFlags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_WRITE_COMB | NVRM_MEM_FLAG_GPU_CACHED;
    if ((resFlags & kNVResFlagBar1CpuVisible) != 0) {
        allocFlags |= NVRM_MEM_FLAG_CPU_VISIBLE;
        if (resFlags & kNVResFlagAppBar1) {
            allocFlags |= NVRM_MEM_FLAG_APP_BAR1;
        }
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
    if ((resFlags & kNVResFlagBar1CpuVisible) == 0 && len >= kHugePageSizeBytes && (len & kHugePageMask) == 0) {
        allocFlags |= NVRM_MEM_FLAG_HUGE_PAGE;
    }

    NVRMMemoryHandle *newRm = nullptr;
    NVRMMemoryDesc newDesc {};
    const IOReturn rc = nvrm_kpi_alloc_memory(accel->getRmAdapter(), len, allocFlags, &newRm, &newDesc);
    if (rc != kIOReturnSuccess || newRm == nullptr) {
        return false;
    }

    lockMaps();
    if (_rmMem != nullptr) {
        unlockMaps();
        nvrm_kpi_free_memory(accel->getRmAdapter(), newRm);
        return true;
    }
    _rmMem = newRm;
    _rmMemDesc = newDesc;
    _rmSubOffset = 0;
    _rmSubSize = 0;
    _vramSlabIdx = -1;
    _subAllocZeroed = false;
    _subAllocHasEv = false;
    unlockMaps();
    accel->accountVramAlloc(newDesc.sizeBytes);
    return true;
}

NVRMMemoryHandle *NVVidMemory::retainRmMemory() {
    lockMaps();
    NVRMMemoryHandle *rm = _rmMem;
    if (rm != nullptr) {
        nvrm_kpi_retain_memory(rm);
    }
    unlockMaps();
    return rm;
}

NVRMMemoryHandle *NVVidMemory::retainRmMemoryWithOffset(uint64_t *outSubOffset) {
    lockMaps();
    NVRMMemoryHandle *rm = _rmMem;
    if (rm != nullptr) {
        nvrm_kpi_retain_memory(rm);
        if (outSubOffset != nullptr) {
            *outSubOffset = _rmSubOffset;
        }
    } else if (outSubOffset != nullptr) {
        *outSubOffset = 0ULL;
    }
    unlockMaps();
    return rm;
}

NVVidMemory *NVResource::retainDisplayMemory() {
    NVScopedLock guard(_dirtyLock);
    if (!_displayReaders && __atomic_test_and_set(&_migrationActive, __ATOMIC_ACQUIRE)) {
        return nullptr;
    }
    auto *memory = OSDynamicCast(NVVidMemory, accelResMemory(this));
    if (memory) {
        memory->retain();
    }
    if (!_displayReaders) {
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
        memory->_displayPinCount == UINT32_MAX) {
#ifdef DEBUG
        const unsigned flags = memory->_unwiring |
                               (!memory->_rmMem << 1) |
                               (!memory->isScanout() << 2) |
                               (memory->isSubAllocated() << 3) |
                               ((memory->getRmSubOffset() != 0) << 4) |
                               ((memory->_displayPinCount == UINT32_MAX) << 5);
        mapGuard.unlock();
        if (displayDebugEnabled()) {
            NVGFX_LOG("display pin failed unwiring/noRM/nonScanout/slab/offset/overflow=0x%x", flags);
        }
#endif
        return false;
    }
    NVScopedLock dirtyGuard(_dirtyLock);
    if (!_displayReaders && __atomic_test_and_set(&_migrationActive, __ATOMIC_ACQUIRE)) {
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
        if (_displayReaders == 0U) {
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
    ++_displayReaders;
    ++memory->_displayPinCount;
    memory->retain();
    return true;
}

void NVResource::unpinForDisplay(NVVidMemory *memory) {
    {
        NVScopedLock mapGuard(memory->_mapLock);
        NVScopedLock dirtyGuard(_dirtyLock);
        --memory->_displayPinCount;
        if (--_displayReaders == 0U) {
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
        _displayDesc.planeCount == desc.planeCount &&
        _displayDesc.planeOffsets[0] == desc.planeOffsets[0] &&
        _displayDesc.planePitches[0] == desc.planePitches[0] &&
        _displayDesc.blockLinear == desc.blockLinear &&
        _displayDesc.genericMemory == desc.genericMemory &&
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
    createDesc.pagePhysAddrs = nullptr;
    createDesc.pageCount = 0U;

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

bool NVVidMemory::consumeSubAllocZeroEvent(bool *outHasEvent, IOAccelEvent *outEv) {
    lockMaps();
    if (!_subAllocZeroed) {
        unlockMaps();
        return false;
    }
    _subAllocZeroed = false;
    if (outHasEvent != nullptr) {
        *outHasEvent = _subAllocHasEv;
    }
    if (_subAllocHasEv && outEv != nullptr) {
        *outEv = _subAllocZeroEv;
    }
    _subAllocHasEv = false;
    unlockMaps();
    return true;
}

bool NVVidMemory::acquirePagingGpuVa(NVRMMemoryHandle *expectedRm, uint64_t *outVa) {
    if (expectedRm == nullptr || outVa == nullptr) {
        return false;
    }
    *outVa = 0;
    lockMaps();
    if (_rmMem == nullptr || _rmMem != expectedRm || _accel == nullptr || _accel->getRmAdapter() == nullptr) {
        unlockMaps();
        return false;
    }
    if (_pagingGpuVa != 0 && _pagingMappedRm == expectedRm) {
        *outVa = _pagingGpuVa;
        unlockMaps();
        return true;
    }
    // Sub-allocations share a 2 MiB slab and must never map the slab base at offset 0.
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

void NVVidMemory::deallocPhysical() {
    struct UnmapEntry {
        NVRMVASpaceHandle *vas;
        uint64_t gpuVa;
    };
    static constexpr uint32_t kInlineUnmaps = 16U;
    UnmapEntry inlineUnmaps[kInlineUnmaps];
    UnmapEntry *unmaps = inlineUnmaps;
    uint32_t unmapCount = 0;
    uint32_t unmapCap = kInlineUnmaps;

    lockMaps();
    if (_displayPinCount) {
        unlockMaps();
        return;
    }
    NVRMDisplaySurfaceHandle *dropDisplaySurf = _displaySurf;
    _displaySurf = nullptr;
    NVRMMemoryHandle *oldRm = _rmMem;
    if (!oldRm) {
        unlockMaps();
        if (dropDisplaySurf && _accel && _accel->getRmAdapter()) {
            nvrm_kpi_display_surface_destroy(_accel->getRmAdapter(), dropDisplaySurf);
        }
        return;
    }
    const uint64_t oldBytes = _rmMemDesc.sizeBytes;
    const uint64_t oldPagingVa = (_pagingMappedRm == oldRm) ? _pagingGpuVa : 0;
    const int32_t oldSlabIdx = _vramSlabIdx;
    const uint64_t oldSubOff = _rmSubOffset;
    const uint64_t oldSubSize = _rmSubSize;
    NVAccelerator *accel = _accel;
    auto *ownerRes = _freeing ? nullptr : OSDynamicCast(NVResource, accelVidMemOwnerRes(this));
    _rmMem = nullptr;
    _pagingMappedRm = nullptr;
    _pagingGpuVa = 0;
    _rmSubOffset = 0;
    _rmSubSize = 0;
    _vramSlabIdx = -1;
    _subAllocZeroed = false;
    _subAllocHasEv = false;
    memset(&_rmMemDesc, 0, sizeof(_rmMemDesc));
    if (ownerRes != nullptr) {
        ownerRes->markFullPageonRequired();
    }

    // Detach bound maps under _mapLock, then perform paging drain and RM calls lock-free.
    while (_boundMapsHead != nullptr) {
        NVMemoryMap *map = _boundMapsHead;
        detachMapLocked(map);
        if (map->_boundVidMem != nullptr && map->_mappedGpuVa != 0) {
            if (unmapCount == unmapCap) {
                const uint32_t newCap = unmapCap * 2U;
                auto *grown = static_cast<UnmapEntry *>(IOMalloc(sizeof(UnmapEntry) * newCap));
                if (grown != nullptr) {
                    memcpy(grown, unmaps, sizeof(UnmapEntry) * unmapCount);
                    if (unmaps != inlineUnmaps) {
                        IOFree(unmaps, sizeof(UnmapEntry) * unmapCap);
                    }
                    unmaps = grown;
                    unmapCap = newCap;
                }
            }
            if (unmapCount < unmapCap) {
                unmaps[unmapCount].vas = map->_boundVaspace;
                unmaps[unmapCount].gpuVa = map->_mappedGpuVa;
                ++unmapCount;
            }
        }
        __atomic_store_n(&map->_boundVidObj, static_cast<NVVidMemory *>(nullptr), __ATOMIC_RELEASE);
        map->_boundVidMem = nullptr;
        map->_boundVaspace = nullptr;
        map->_mappedGpuVa = 0;
    }
    unlockMaps();

    if (dropDisplaySurf != nullptr && accel != nullptr && accel->getRmAdapter() != nullptr) {
        nvrm_kpi_display_surface_destroy(accel->getRmAdapter(), dropDisplaySurf);
    }

    if (accel != nullptr) {
        // Slab siblings share the RM handle and paging VA, but retire independently.
        const bool slab = oldSlabIdx >= 0;
        accel->drainPagingForTag(_pagingTag, slab ? nullptr : oldRm);
        if (auto *adapter = accel->getRmAdapter()) {
            if (!slab && oldPagingVa != 0) {
                nvrm_kpi_unmap_gpu_va(adapter, nullptr, oldRm, oldPagingVa);
            }
            for (uint32_t i = 0; i < unmapCount; ++i) {
                nvrm_kpi_unmap_gpu_va(adapter, unmaps[i].vas, oldRm, unmaps[i].gpuVa);
            }
            if (slab) {
                nvrm_kpi_release_memory(adapter, oldRm);
            } else {
                nvrm_kpi_free_memory(adapter, oldRm);
            }
        }
        if (slab) {
            accel->freeVramSubAlloc(oldSlabIdx, oldSubOff, oldSubSize);
        } else {
            accel->accountVramFree(oldBytes);
        }
    }
    if (unmaps != inlineUnmaps) {
        IOFree(unmaps, sizeof(UnmapEntry) * unmapCap);
    }
}

uint64_t NVVidMemory::getPhysicalSegment(unsigned long long offset, unsigned long long *outLen) {
    lockMaps();
    const uint64_t logicalSize = (_vramSlabIdx >= 0 && _rmSubSize > 0) ? _rmSubSize : _rmMemDesc.sizeBytes;
    uint64_t addr = 0;
    if (_rmMem &&
        _rmMemDesc.bar1BusAddr &&
        offset < logicalSize &&
        _rmSubOffset <= _rmMemDesc.sizeBytes &&
        logicalSize <= _rmMemDesc.sizeBytes - _rmSubOffset) {
        addr = _rmMemDesc.bar1BusAddr + _rmSubOffset + offset;
    }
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
    if (!source ||
        !destination ||
        source == destination ||
        !_mappingLock ||
        __atomic_load_n(&_acceleratorLockOwner, __ATOMIC_ACQUIRE) != current_thread()) {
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
            map->_boundVidMem) {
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
    return super::prepare();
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
    NVExternalMapOperation guard(_accel);
    if (_accel == nullptr || _accel->getRmAdapter() == nullptr) {
        return false;
    }

    releaseFromGPUPageTable();

    const uint64_t gpuVa = getGPUVirtualAddress();
    const uint64_t length = getLength();
    if (gpuVa == 0 || length == 0) {
        return false;
    }

    const IOAccelMemory *memObj = accelMemMapMemory(this);
    IOAccelTask *taskObj = accelMemMapTask(this);

    auto *nvTask = OSDynamicCast(NVTask, taskObj);
    NVRMVASpaceHandle *vas = (nvTask != nullptr) ? nvTask->getRmVASpace() : nullptr;

    // VidMemory owns an RM VIDMEM allocation; retain under _mapLock before RM map calls.
    auto *vidMem = OSDynamicCast(NVVidMemory, const_cast<IOAccelMemory *>(memObj));
    if (vidMem != nullptr) {
        uint64_t subOff = 0;
        NVRMMemoryHandle *rmHandle = vidMem->retainRmMemoryWithOffset(&subOff);
        if (!rmHandle && vidMem->isBar1CpuVisible()) {
            return false;
        }
        if (rmHandle == nullptr) {
            (void)vidMem->wire();
            rmHandle = vidMem->retainRmMemoryWithOffset(&subOff);
        }
        if (rmHandle == nullptr) {
            NVGFX_LOG("NVMemoryMap: vidmem wire failed (len=%llu)", length);
            return false;
        }
        uint64_t mappedVa = 0;
        const IOReturn mapRc =
            nvrm_kpi_map_gpu_va(_accel->getRmAdapter(), vas, rmHandle, gpuVa, subOff, length, 0, &mappedVa);
        if (mapRc != kIOReturnSuccess || mappedVa != gpuVa) {
            if (mapRc == kIOReturnSuccess && mappedVa != 0) {
                nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), vas, rmHandle, mappedVa);
            }
            nvrm_kpi_release_memory(_accel->getRmAdapter(), rmHandle);
            NVGFX_LOG("NVMemoryMap: vidmem map_gpu_va failed (rc=0x%x len=%llu)", mapRc, length);
            return false;
        }
        vidMem->lockMaps();
        if (vidMem->getRmMemory() != rmHandle || vidMem->getRmSubOffset() != subOff) {
            vidMem->unlockMaps();
            nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), vas, rmHandle, mappedVa);
            nvrm_kpi_release_memory(_accel->getRmAdapter(), rmHandle);
            return false;
        }
        _rmMem = nullptr;
        _boundVidMem = rmHandle;
        _boundVaspace = vas;
        _mappedGpuVa = mappedVa;
        __atomic_store_n(&_boundVidObj, vidMem, __ATOMIC_RELEASE);
        vidMem->attachMapLocked(this);
        vidMem->unlockMaps();
        nvrm_kpi_release_memory(_accel->getRmAdapter(), rmHandle);
        return true;
    }

    uint64_t *physPages = nullptr;
    uint32_t pageCount = 0;
    if (!nvExtractPagesFromAccelMemory(memObj, length, &physPages, &pageCount)) {
        NVGFX_LOG("NVMemoryMap: extractPagesFromAccelMemory failed (len=%llu)", length);
        return false;
    }

    const uint32_t sysImportFlags = nvSysMemoryImportFlags(memObj);
    NVRMMemoryHandle *rmMem = nullptr;
    const IOReturn importRc =
        nvrm_kpi_import_phys_memory_owned(_accel->getRmAdapter(), physPages, pageCount, sysImportFlags, &rmMem);
    if (importRc != kIOReturnSuccess || rmMem == nullptr) {
        NVGFX_LOG("NVMemoryMap: import_phys_memory failed (rc=0x%x pages=%u)", importRc, pageCount);
        return false;
    }

    uint64_t mappedVa = 0;
    const IOReturn mapRc = nvrm_kpi_map_gpu_va(
        _accel->getRmAdapter(), vas, rmMem, gpuVa, 0, static_cast<uint64_t>(pageCount) << 12, 0, &mappedVa);
    if (mapRc != kIOReturnSuccess || mappedVa != gpuVa) {
        if (mapRc == kIOReturnSuccess && mappedVa != 0) {
            nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), vas, rmMem, mappedVa);
        }
        NVGFX_LOG("NVMemoryMap: sysmem map_gpu_va failed (rc=0x%x pages=%u)", mapRc, pageCount);
        nvrm_kpi_free_memory(_accel->getRmAdapter(), rmMem);
        return false;
    }

    _rmMem = rmMem;
    _boundVidMem = nullptr;
    _boundVaspace = vas;
    _mappedGpuVa = mappedVa;
    return true;
}

void NVMemoryMap::releaseFromGPUPageTable() {
    NVExternalMapOperation guard(_accel);
    NVRMMemoryHandle *vidRm = nullptr;
    NVRMVASpaceHandle *vidVas = nullptr;
    uint64_t vidVa = 0;
    NVVidMemory *vm = __atomic_load_n(&_boundVidObj, __ATOMIC_ACQUIRE);
    if (vm != nullptr) {
        vm->lockMaps();
        if (__atomic_load_n(&_boundVidObj, __ATOMIC_RELAXED) == vm) {
            vm->detachMapLocked(this);
            vidRm = _boundVidMem;
            if (vidRm != nullptr) {
                nvrm_kpi_retain_memory(vidRm);
            }
            vidVas = _boundVaspace;
            vidVa = _mappedGpuVa;
            __atomic_store_n(&_boundVidObj, static_cast<NVVidMemory *>(nullptr), __ATOMIC_RELEASE);
            _boundVidMem = nullptr;
            _boundVaspace = nullptr;
            _mappedGpuVa = 0;
        }
        vm->unlockMaps();
    }
    if (_accel != nullptr && _accel->getRmAdapter() != nullptr) {
        if (vidRm != nullptr) {
            if (vidVa != 0) {
                nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), vidVas, vidRm, vidVa);
            }
            nvrm_kpi_release_memory(_accel->getRmAdapter(), vidRm);
        }
        if (_rmMem != nullptr) {
            if (_mappedGpuVa != 0) {
                nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), _boundVaspace, _rmMem, _mappedGpuVa);
            }
            nvrm_kpi_free_memory(_accel->getRmAdapter(), _rmMem);
        }
    }
    _rmMem = nullptr;
    __atomic_store_n(&_boundVidObj, static_cast<NVVidMemory *>(nullptr), __ATOMIC_RELEASE);
    _boundVidMem = nullptr;
    _boundVaspace = nullptr;
    _mappedGpuVa = 0;
}

void NVMemoryMap::updateGPUPageTable() { commitIntoGPUPageTable(); }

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
