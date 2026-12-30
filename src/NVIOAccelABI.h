//
// NVIOAccelABI.h
// NVDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NV_IOACCEL_ABI_H
#define NV_IOACCEL_ABI_H

#include <stddef.h>
#include <stdint.h>

enum {
    kNVStatusPageMagic = 0x4E565350U,
    kNVStatusPageVersion = 1U,
    kNVKernelCmdGpfifoSubmit = 0x00010000U,
    kNVSubmitFlagExplicitCoherency = 1U << 0,
    kNVSubmitFlagNeedSysmemRead = 1U << 1,
    kNVSubmitFlagNeedSysmemWrite = 1U << 2,
    kNVSubmitFlagAsyncCopy = 1U << 3,
    kNVSubmitFlagComputeOnly = 1U << 4,
    kNVSubmitFlagReuseChannel = 1U << 5,
    kNVSubmitFlagInitChannel = 1U << 6,
    kNVSubmitFlagNoCompute = 1U << 7,
    kNVSubmitFlagFragmentInterlock = 1U << 8,
    kNVSubmitFlagNvk = 1U << 9,
    kNVGpfifoSync = 1U << 0,
    kNVGpfifoOptionalZcull = 1U << 1,
    kNVGpfifoIncomplete = 1U << 2,
};

enum {
    kNVResArgsMagic = 0x4E565231U,
    kNVResFlagBar1CpuVisible = 1U << 0,
    kNVResFlagCompressed = 1U << 1,
    kNVResFlagLinearShadow = 1U << 2,
    kNVResFlagDepthZ16 = 1U << 3,
    kNVResFlagDepthZ24S8 = 1U << 4,
    kNVResFlagDepthZ32F = 1U << 5,
    kNVResFlagDepthZ32FS8 = 1U << 6,
    kNVResFlagStencilS8 = 1U << 7,
    kNVResFlagStatusPage = 1U << 8,
    kNVResFlagBlockLinear = 1U << 10,
    kNVResFlagScanout = 1U << 11,
    kNVResFlagAppBar1 = 1U << 12,
    kNVResFlagManagedConstants = 1U << 13,
    kNVResFlagPinResident = 1U << 14,
};

enum {
    kNVResInfoMagic = 0x4E564931U,
    kNVResInfoFlagBar1Mapped = 1U << 0,
    kNVResInfoFlagCompressed = 1U << 1,
    kNVResInfoFlagVram = 1U << 2,
    kNVResInfoFlagBlockLinear = 1U << 3,
    kNVResInfoFlagStatusMapped = 1U << 4,
    kNVResInfoFlagPteVerified = 1U << 5,
    kNVResInfoFlagPitchLinear = 1U << 6,
    kNVDirtyVendorTexRectBase = 0x10000000U,
};

enum NVSurfaceInfoWord {
    kNVSurfaceTilePitch,
    kNVSurfaceGeometry,
    kNVSurfaceWidth,
    kNVSurfaceHeight,
    kNVSurfaceLinearPitch,
    kNVSurfaceInfoWords
};

typedef struct NVGpfifoWireEntry {
    uint64_t gpu_va;
    uint32_t dword_count;
    uint32_t flags;
} NVGpfifoWireEntry;

typedef struct NVKernelCmdGpfifoSubmitHeader {
    uint32_t type;
    uint32_t size;
    uint32_t entryCount;
    uint32_t flags;
} NVKernelCmdGpfifoSubmitHeader;

typedef struct IOAccelNewResourceData {
    uint32_t type;
    uint32_t cache_mode;
    uint16_t plane_width;
    uint16_t plane_height;
    uint32_t plane_pitch;
    uint64_t vidmem_size;
    uint64_t sysmem_size;
    uint8_t version_tag;
    uint8_t num_levels;
    uint8_t bpp;
    uint8_t pad23;
    uint32_t flags;
    uint64_t alignment;
    uint64_t map_address;
    uint64_t map_length;
    union {
        uint64_t user_ptr[2];
        struct {
            uint32_t surface_id;
            uint32_t surface_plane;
            uint64_t surface_flags;
        };
    };
    uint64_t virtual_size;
    uint64_t resident_size;
    uint64_t extra;
} IOAccelNewResourceData;

typedef struct IOAccelNewResourceArgs {
    IOAccelNewResourceData data;
} IOAccelNewResourceArgs;

typedef struct NVAccelNewResourceArgs {
    IOAccelNewResourceArgs base;
    uint32_t nvMagic;
    uint32_t nvFlags;
    uint64_t nvReserved;
} NVAccelNewResourceArgs;

typedef struct NVResourceInfoReturn {
    uint32_t magic;
    uint32_t flags;
    uint64_t bar1UserVa;
    uint64_t sizeBytes;
    uint32_t pteKind;
    uint32_t reserved[kNVSurfaceInfoWords];
} NVResourceInfoReturn;

typedef struct NVSharedStatusPage {
    uint32_t magic;
    uint32_t version;
    uint32_t channelResetGen;
    uint32_t reservedDisplayMask;
    uint32_t ptimerSeq;
    uint32_t pmResumeGen;
    uint64_t ptimerCalibHostNs;
    uint64_t ptimerCalibGpuNs;
} NVSharedStatusPage;

#ifdef __cplusplus
#define NV_ABI_ASSERT static_assert
#else
#define NV_ABI_ASSERT _Static_assert
#endif
NV_ABI_ASSERT(sizeof(NVGpfifoWireEntry) == 16, "GPFIFO entry ABI");
NV_ABI_ASSERT(sizeof(NVKernelCmdGpfifoSubmitHeader) == 16, "GPFIFO header ABI");
NV_ABI_ASSERT(sizeof(IOAccelNewResourceArgs) == 0x68 && offsetof(IOAccelNewResourceData, user_ptr) == 0x40,
              "IOAccelerator resource ABI");
NV_ABI_ASSERT(sizeof(NVAccelNewResourceArgs) == 0x78 && offsetof(NVAccelNewResourceArgs, nvMagic) == 0x68,
              "Resource trailer ABI");
NV_ABI_ASSERT(sizeof(NVResourceInfoReturn) == 0x30, "Resource info ABI");
NV_ABI_ASSERT(sizeof(NVSharedStatusPage) == 40 && offsetof(NVSharedStatusPage, ptimerCalibHostNs) == 24,
              "Status page ABI");
#undef NV_ABI_ASSERT

#endif
