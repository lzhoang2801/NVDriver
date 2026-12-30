//
// NVKernelDarwinABI.h
// NVGeForce / nvkmd_darwin shared ABI
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvkernel_darwin_abi_h
#define nvgeforce_nvkernel_darwin_abi_h

#include "../../../../NVIOAccelABI.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NV_KERNEL_DARWIN_ABI_VERSION 2U

// Vendor-private IOAccelSharedUserClient2 externalMethod selectors.
// Selectors < 0x100 belong to Apple's IOAcceleratorFamily2 and pass straight to super.
#define kNVSharedExtMethodBase 0x100U
#define kNVSharedSelGetDeviceInfo 0x100U
#define kNVSharedSelVaReserve 0x101U
#define kNVSharedSelVaFree 0x102U
#define kNVSharedSelVaBind 0x103U
#define kNVSharedSelVaUnbind 0x104U
#define kNVSharedSelReadPtimer 0x107U

#define NV_KABI_PAGE_SMALL_BYTES 4096ULL
#define NV_KABI_PAGE_BIG_BYTES (64ULL << 10)
#define NV_KABI_PAGE_HUGE_BYTES (2ULL << 20)

// Reservations carry exactly one page size selected by the allocator.
#define NV_KABI_VA_FLAG_SPARSE (1U << 0)
#define NV_KABI_VA_FLAG_REPLAY (1U << 1)
#define NV_KABI_VA_FLAG_FIXED (1U << 2)
#define NV_KABI_VA_FLAG_GART (1U << 3)
#define NV_KABI_VA_FLAG_PAGE_4KB (1U << 4)
#define NV_KABI_VA_FLAG_PAGE_BIG (1U << 5)
#define NV_KABI_VA_FLAG_PAGE_HUGE (1U << 6)

// Explicit VA bind flags (NVKernelVaBindIn::flags).
#define NV_KABI_BIND_FLAG_READ_ONLY (1U << 0)
#define NV_KABI_BIND_FLAG_PTE_KIND_OVERRIDE (1U << 1)
#define NV_KABI_BIND_FLAG_PAGE_4KB (1U << 2)
#define NV_KABI_BIND_FLAG_PAGE_BIG (1U << 3)
#define NV_KABI_BIND_FLAG_PAGE_HUGE (1U << 4)

typedef struct NVKernelDeviceInfoOut {
    uint32_t abiVersion;
    uint32_t kpiVersion;
    uint32_t gpuIndex;
    uint32_t gpuId;
    uint16_t pciVendorId;
    uint16_t pciDeviceId;
    uint16_t pciSubVendorId;
    uint16_t pciSubDeviceId;
    uint32_t pciDomain;
    uint8_t pciBus;
    uint8_t pciDevice;
    uint8_t pciFunction;
    uint8_t pciRevisionId;
    uint32_t pmcBoot0;
    uint32_t arch;
    uint16_t chipset;
    uint8_t smVersion;
    uint8_t extendedBaseSupported;
    uint8_t compressionSupported;
    uint8_t asyncComputeSupported;
    uint8_t nvdecEngineCount;
    uint8_t nvencEngineCount;
    uint32_t gpcCount;
    uint32_t tpcCount;
    uint32_t rtCoreCount;
    uint32_t rtCoreCountValid;
    uint32_t clsGpfifo;
    uint32_t clsEng3D;
    uint32_t clsCompute;
    uint32_t clsCopy;
    uint32_t clsEng2D;
    uint32_t clsM2mf;
    uint32_t clsNvdec;
    uint32_t clsNvenc;
    uint64_t vramSizeBytes;
    uint64_t bar1LengthBytes;
    uint64_t bar1WcBudgetBytes;
    uint64_t vaStart;
    uint64_t vaEnd;
    uint64_t replayVaStart;
    uint64_t replayVaEnd;
    uint32_t zcullWidthAlignPixels;
    uint32_t zcullHeightAlignPixels;
    uint32_t zcullPixelSquaresByAliquots;
    uint32_t zcullAliquotTotal;
    uint32_t zcullRegionByteMultiplier;
    uint32_t zcullRegionHeaderSize;
    uint32_t zcullSubregionHeaderSize;
    uint32_t zcullSubregionCount;
    uint32_t zcullSubregionWidthAlignPixels;
    uint32_t zcullSubregionHeightAlignPixels;
    char chipName[64];
} NVKernelDeviceInfoOut;

typedef struct NVKernelVaReserveIn {
    uint64_t fixedGpuVa;
    uint64_t sizeBytes;
    uint64_t alignBytes;
    uint32_t flags;
    uint32_t reserved;
} NVKernelVaReserveIn;

typedef struct NVKernelVaReserveOut {
    uint64_t gpuVa;
    uint64_t sizeBytes;
    uint32_t vaHandleId;
    uint32_t reserved;
} NVKernelVaReserveOut;

typedef struct NVKernelVaFreeIn {
    uint32_t vaHandleId;
    uint32_t reserved;
} NVKernelVaFreeIn;

typedef struct NVKernelVaBindIn {
    uint32_t vaHandleId;
    uint32_t resourceId;
    uint64_t vaOffsetBytes;
    uint64_t memOffsetBytes;
    uint64_t rangeBytes;
    uint32_t pteKind;
    uint32_t flags;
} NVKernelVaBindIn;

typedef struct NVKernelVaUnbindIn {
    uint32_t vaHandleId;
    uint32_t reserved;
    uint64_t vaOffsetBytes;
    uint64_t rangeBytes;
} NVKernelVaUnbindIn;

typedef struct NVKernelReadPtimerOut {
    uint64_t gpuTimeNs;
} NVKernelReadPtimerOut;

#ifdef __cplusplus
}
#endif

#endif
