//
// NVRMOpenKPI.h
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_kpi_h
#define nvrmopen_kpi_h

#include <stdint.h>
#include <stdbool.h>
#include <IOKit/IOReturn.h>

#ifdef __cplusplus
class IODMACommand;
extern "C" {
#endif

#ifndef NVRM_EXPORT
#define NVRM_EXPORT __attribute__((visibility("default")))
#endif

#define NVRM_OPEN_KPI_VERSION 20U

#define NVRM_MSG_ACCELERATOR_START_FAILED iokit_vendor_specific_msg(0x1601U)

#define NVRM_EVENT_MASK_FIFO_COMPLETE (1U << 0)
#define NVRM_EVENT_MASK_RC_ERROR (1U << 31)

typedef enum NVRMGpuArch {
    NVRM_ARCH_UNSUPPORTED = 0,
    NVRM_ARCH_TURING = 0x16,
    NVRM_ARCH_AMPERE = 0x17,
    NVRM_ARCH_ADA = 0x19,
    NVRM_ARCH_BLACKWELL = 0x1B,
} NVRMGpuArch;

typedef struct NVRMGpuClassTable {
    uint32_t clsGpfifo;
    uint32_t clsUsermode;
    uint32_t clsEng3D;
    uint32_t clsCompute;
    uint32_t clsCopy;
    uint32_t clsNvdec;
    uint32_t clsNvenc;
    uint32_t clsDisplay;
    uint32_t clsEng2D;
    uint32_t clsM2mf;
} NVRMGpuClassTable;

typedef enum NVRMDisplayCapability {
    NVRM_DISPLAY_QUERY_FAILED = 0,
    NVRM_DISPLAYLESS,
    NVRM_DISPLAY_CAPABLE,
} NVRMDisplayCapability;

typedef struct NVRMZcullInfo {
    uint32_t widthAlignPixels;
    uint32_t heightAlignPixels;
    uint32_t pixelSquaresByAliquots;
    uint32_t aliquotTotal;
    uint32_t zcullRegionByteMultiplier;
    uint32_t zcullRegionHeaderSize;
    uint32_t zcullSubregionHeaderSize;
    uint32_t subregionCount;
    uint32_t subregionWidthAlignPixels;
    uint32_t subregionHeightAlignPixels;
} NVRMZcullInfo;

typedef struct NVRMGpuInfo {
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
    uint8_t extendedBaseSupported;
    uint32_t pmcBoot0;
    NVRMGpuArch arch;
    uint8_t smVersion;
    uint8_t gspRmActive;
    uint64_t vramSizeBytes;
    uint64_t bar0PhysAddr;
    uint64_t bar0Length;
    uint64_t bar1PhysAddr;
    uint64_t bar1Length;
    uint64_t bar2PhysAddr;
    uint64_t bar2Length;
    uint64_t bar1WcBudgetBytes;
    uint8_t compressionSupported;
    uint8_t asyncComputeSupported;
    uint8_t nvdecEngineCount;
    uint8_t nvencEngineCount;
    NVRMDisplayCapability displayCapability;
    NVRMGpuClassTable classes;
    char chipName[64];
    uint16_t chipset;
    uint8_t rtCoreCountValid;
    NVRMZcullInfo zcull;
    uint32_t rtCoreCount;
    uint32_t gpcCount;
    uint32_t tpcCount;
} NVRMGpuInfo;

typedef struct NVRMOpenAdapter NVRMOpenAdapter;
typedef struct NVRMChannelHandle NVRMChannelHandle;
typedef struct NVRMMemoryHandle NVRMMemoryHandle;
typedef struct NVRMVASpaceHandle NVRMVASpaceHandle;
typedef struct NVRMVaRangeHandle NVRMVaRangeHandle;
typedef struct NVRMDisplaySurfaceHandle NVRMDisplaySurfaceHandle;

typedef void (*NVRMEventCallbackFn)(void *context, uint32_t engineMask);

#define NVRM_ENGINE_GR 0U
#define NVRM_ENGINE_COPY 1U
#define NVRM_ENGINE_NVDEC 2U
#define NVRM_ENGINE_NVENC 3U
#define NVRM_ENGINE_ASYNC_COMPUTE 4U

typedef struct NVRMChannelCreateParams {
    uint32_t gpfifoEntries;     // power of two
    uint32_t engineType;        // 0 = GR/Compute, 1 = Copy, 2 = NVDEC, 3 = NVENC, 4 = Async Compute
    NVRMVASpaceHandle *vaspace; // nullptr = default kernel GMMU VA space
} NVRMChannelCreateParams;

// AFFINITY and ORDERING_TICKET each contribute an eight-bit index.
#define NVRM_INTERLOCK_ENTRIES (1U << 16)
#define NVRM_INTERLOCK_CBUF_BYTES 64U

typedef struct NVRMChannelInfo {
    uint64_t gpfifoGpuVa;
    void *gpfifoCpuAddr;
    uint32_t gpfifoEntries;
    uint32_t doorbellToken;
    volatile uint32_t *userdCpuAddr;
    volatile uint32_t *doorbellCpuAddr;
    volatile uint32_t *workSubmitTokenNotif;
    uint64_t pushbufGpuVa;
    uint32_t *pushbufCpuAddr;
    uint32_t pushbufDwords;
    uint32_t clsGpfifo;
    uint8_t extendedBaseSupported;
    const bool *zcullReady;
} NVRMChannelInfo;

#define NVRM_MEM_FLAG_VIDMEM (1U << 0)
#define NVRM_MEM_FLAG_SYSMEM (1U << 1)
#define NVRM_MEM_FLAG_CONTIGUOUS (1U << 2)
#define NVRM_MEM_FLAG_WRITE_COMB (1U << 3)
#define NVRM_MEM_FLAG_CACHED (1U << 4)
#define NVRM_MEM_FLAG_GPU_CACHED (1U << 5)
#define NVRM_MEM_FLAG_READ_ONLY (1U << 6)
#define NVRM_MEM_FLAG_HUGE_PAGE (1U << 7)
#define NVRM_MEM_FLAG_CPU_VISIBLE (1U << 8)
#define NVRM_MEM_FLAG_COMPRESSED (1U << 9)
#define NVRM_MEM_FLAG_DEPTH_Z16 (1U << 10)
#define NVRM_MEM_FLAG_DEPTH_Z24S8 (1U << 11)
#define NVRM_MEM_FLAG_DEPTH_Z32F (1U << 12)
#define NVRM_MEM_FLAG_DEPTH_Z32FS8 (1U << 13)
#define NVRM_MEM_FLAG_STENCIL_S8 (1U << 14)
#define NVRM_MEM_FLAG_DEPTH_MASK (0x1FU << 10)
#define NVRM_MEM_FLAG_BLOCK_LINEAR (1U << 15)
#define NVRM_MEM_FLAG_SCANOUT (1U << 16)
#define NVRM_MEM_FLAG_ALLOW_4K (1U << 17)

typedef struct NVRMMemoryDesc {
    uint64_t sizeBytes;
    uint64_t physOrDmaAddr;
    uint64_t bar1BusAddr;
    void *kernelCpuAddr;
    uint32_t flags;
    uint32_t pageCount;
    uint32_t rmMemoryHandle;
    uint32_t pteKind;
} NVRMMemoryDesc;

typedef enum NVRMDisplayPixelFormat {
    NVRM_DISPLAY_FMT_A8R8G8B8 = 0,
    NVRM_DISPLAY_FMT_X8R8G8B8 = 1,
    NVRM_DISPLAY_FMT_A2B10G10R10 = 2,
    NVRM_DISPLAY_FMT_A2R10G10B10 = 3,
    NVRM_DISPLAY_FMT_A8B8G8R8 = 4,
    NVRM_DISPLAY_FMT_X8B8G8R8 = 5,
    NVRM_DISPLAY_FMT_RF16GF16BF16AF16 = 6,
    NVRM_DISPLAY_FMT_X2B10G10R10_XR = 9,
} NVRMDisplayPixelFormat;

typedef enum NVRMDisplayBlendMode {
    NVRM_DISPLAY_BLEND_OPAQUE = 0,
    NVRM_DISPLAY_BLEND_PREMULT_ALPHA = 1,
} NVRMDisplayBlendMode;

typedef enum NVRMDisplayHeadEventType {
    NVRM_DISPLAY_EVENT_FLIP_OCCURRED = 1,
    NVRM_DISPLAY_EVENT_MODESET = 4,
} NVRMDisplayHeadEventType;

typedef void (*NVRMDisplayHeadEventFn)(void *context, uint32_t headIndex, uint32_t eventType, uint64_t data);

typedef struct NVRMDisplaySurfaceDesc {
    uint32_t width;
    uint32_t height;
    uint32_t pixelFormat; // NVRMDisplayPixelFormat
    uint32_t pitch;
    uint8_t blockLinear;
    uint8_t log2GobsPerBlockY;
    NVRMMemoryHandle *rmMemory;
} NVRMDisplaySurfaceDesc;

static inline bool nvrmDisplaySurfaceFits(const NVRMDisplaySurfaceDesc *desc, uint32_t flags, uint64_t bytes) {
    const uint32_t required = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_SCANOUT | NVRM_MEM_FLAG_CONTIGUOUS;
    const uint32_t forbidden = NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_COMPRESSED | NVRM_MEM_FLAG_DEPTH_MASK;
    if ((flags & required) != required || (flags & forbidden) != 0U) {
        return false;
    }
    if (desc->width == 0U ||
        desc->width > UINT16_MAX ||
        desc->height == 0U ||
        desc->height > UINT16_MAX ||
        (desc->pixelFormat > NVRM_DISPLAY_FMT_RF16GF16BF16AF16 &&
         desc->pixelFormat != NVRM_DISPLAY_FMT_X2B10G10R10_XR)) {
        return false;
    }
    const uint32_t bpp = desc->pixelFormat == NVRM_DISPLAY_FMT_RF16GF16BF16AF16 ? 8U : 4U;
    const uint32_t pitch = desc->pitch;
    const bool tiled = (flags & NVRM_MEM_FLAG_BLOCK_LINEAR) != 0U;
    if (pitch < desc->width * bpp ||
        (pitch & (tiled ? 63U : 255U)) != 0U ||
        (pitch >> 6) > 8191U ||
        desc->blockLinear != tiled ||
        desc->log2GobsPerBlockY > (tiled ? 5U : 0U)) {
        return false;
    }
    const uint32_t rows = tiled ? (8U << desc->log2GobsPerBlockY) : 1U;
    const uint32_t padded = (desc->height + rows - 1U) & ~(rows - 1U);
    return (uint64_t)pitch * padded <= bytes;
}

typedef struct NVRMDisplayHeadInfo {
    uint8_t active;
    uint32_t width;
    uint32_t height;
} NVRMDisplayHeadInfo;

typedef struct NVRMDisplayCscMatrix {
    // S3.16 fixed-point 3x4 color space conversion matrix (1.0 == 0x10000).
    int32_t m[3][4];
} NVRMDisplayCscMatrix;

#define NVRM_DISPLAY_DEGAMMA_SRGB 0x10DE000000000010ULL
#define NVRM_DISPLAY_DEGAMMA_LINEAR 0x10DE000000000020ULL

typedef struct NVRMDisplayLutUpdate {
    const uint16_t *red;
    const uint16_t *green;
    const uint16_t *blue;
    uint32_t entryCount;
    uint32_t bitWidth;
    uint8_t enabled;
    uint8_t isFp16;
    uint8_t reserved[2];
} NVRMDisplayLutUpdate;

typedef struct NVRMDisplayLayerFlip {
    uint8_t enabled;
    uint8_t layerIndex;
    uint8_t blendMode; // NVRMDisplayBlendMode
    NVRMDisplaySurfaceHandle *surface;
    uint16_t srcX;
    uint16_t srcY;
    uint16_t srcWidth;
    uint16_t srcHeight;
    int16_t dstX;
    int16_t dstY;
    uint16_t dstWidth;
    uint16_t dstHeight;
    uint8_t minPresentInterval;
    uint8_t tearing;
} NVRMDisplayLayerFlip;

#define NVRM_DISPLAY_MAX_FLIP_LAYERS 2U

typedef struct NVRMDisplayFlipRequestEx {
    uint32_t headIndex;
    uint8_t commit;
    uint8_t layerCount;
    uint8_t hasCscMatrix;
    uint8_t hasPreLut;
    uint8_t hasPostLut;
    uint8_t reserved[3];
    NVRMDisplayLayerFlip layers[NVRM_DISPLAY_MAX_FLIP_LAYERS];
    NVRMDisplayCscMatrix cscMatrix;
    NVRMDisplayLutUpdate preLut;
    NVRMDisplayLutUpdate postLut;
    uint64_t *outFlipSeq;
    void *readerOwner; // Optional OSObject retained through head quiescence.
} NVRMDisplayFlipRequestEx;

NVRM_EXPORT uint32_t nvrm_kpi_get_version(void);

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_bdf(uint32_t domain,
                                                            uint8_t bus,
                                                            uint8_t device,
                                                            uint8_t function);

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_index(uint32_t gpuIndex);

NVRM_EXPORT IOReturn nvrm_kpi_get_gpu_info(NVRMOpenAdapter *adapter, NVRMGpuInfo *outInfo);

NVRM_EXPORT IOReturn nvrm_kpi_rmapi_op(NVRMOpenAdapter *adapter, void *opsCmd);

NVRM_EXPORT IOReturn nvrm_kpi_vaspace_alloc(NVRMOpenAdapter *adapter,
                                            uint64_t vaBase,
                                            uint64_t vaSize,
                                            NVRMVASpaceHandle **outVaspace);

NVRM_EXPORT void nvrm_kpi_vaspace_retain(NVRMVASpaceHandle *vaspace);
NVRM_EXPORT void nvrm_kpi_vaspace_free(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace);

NVRM_EXPORT IOReturn nvrm_kpi_alloc_memory(NVRMOpenAdapter *adapter,
                                           uint64_t sizeBytes,
                                           uint32_t flags,
                                           NVRMMemoryHandle **outHandle,
                                           NVRMMemoryDesc *outDesc);

#ifdef __cplusplus
// Successful import transfers the DMA command and the caller's prepared descriptor reference to RM.
NVRM_EXPORT IOReturn nvrm_kpi_import_dma_memory(NVRMOpenAdapter *adapter,
                                                IODMACommand *dma,
                                                uint64_t *pages,
                                                uint32_t pageCount,
                                                uint32_t flags,
                                                NVRMMemoryHandle **outHandle);
#endif

NVRM_EXPORT IOReturn nvrm_kpi_import_phys_memory_owned(NVRMOpenAdapter *adapter,
                                                       uint64_t *pagePhysAddrs,
                                                       uint32_t pageCount,
                                                       uint32_t flags,
                                                       NVRMMemoryHandle **outHandle);

// Consumes the page array on every path and the prepared wire only on success.
NVRM_EXPORT IOReturn nvrm_kpi_import_wired_memory(NVRMOpenAdapter *adapter,
                                                  uint64_t *pagePhysAddrs,
                                                  uint32_t pageCount,
                                                  uint32_t flags,
                                                  void *wire,
                                                  void (*releaseWire)(void *),
                                                  NVRMMemoryHandle **outHandle);

NVRM_EXPORT bool nvrm_kpi_has_gpu_mappings(const NVRMOpenAdapter *adapter, const NVRMMemoryHandle *memory);

NVRM_EXPORT void nvrm_kpi_retain_memory(NVRMMemoryHandle *handle);

NVRM_EXPORT void nvrm_kpi_release_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

NVRM_EXPORT void nvrm_kpi_free_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

NVRM_EXPORT IOReturn nvrm_kpi_query_mapping_kind(
    NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace, uint64_t gpuVa, uint64_t length, uint32_t *outKind);

#define NVRM_VA_FLAG_SPARSE (1U << 0)
#define NVRM_VA_FLAG_FIXED (1U << 1)
#define NVRM_VA_FLAG_PAGE_4KB (1U << 2)
#define NVRM_VA_FLAG_PAGE_BIG (1U << 3)
#define NVRM_VA_FLAG_PAGE_HUGE (1U << 4)

#define NVRM_MAP_EX_FLAG_READ_ONLY (1U << 0)
#define NVRM_MAP_EX_FLAG_PTE_KIND_OVERRIDE (1U << 1)
#define NVRM_MAP_EX_FLAG_PAGE_4KB (1U << 2)
#define NVRM_MAP_EX_FLAG_PAGE_BIG (1U << 3)
#define NVRM_MAP_EX_FLAG_PAGE_HUGE (1U << 4)

NVRM_EXPORT IOReturn nvrm_kpi_vaspace_reserve_va(NVRMOpenAdapter *adapter,
                                                 NVRMVASpaceHandle *vaspace,
                                                 uint64_t fixedGpuVa,
                                                 uint64_t sizeBytes,
                                                 uint64_t alignBytes,
                                                 uint32_t flags,
                                                 uint64_t *outGpuVa,
                                                 NVRMVaRangeHandle **outVaRange);

NVRM_EXPORT IOReturn nvrm_kpi_vaspace_free_va(NVRMOpenAdapter *adapter,
                                              NVRMVASpaceHandle *vaspace,
                                              NVRMVaRangeHandle *vaRange);

NVRM_EXPORT IOReturn nvrm_kpi_map_gpu_va_ex(NVRMOpenAdapter *adapter,
                                            NVRMVASpaceHandle *vaspace,
                                            NVRMVaRangeHandle *vaRange,
                                            NVRMMemoryHandle *memory,
                                            uint64_t fixedGpuVa,
                                            uint64_t offsetBytes,
                                            uint64_t sizeBytes,
                                            uint32_t flags,
                                            uint32_t pteKind,
                                            uint64_t *outGpuVa);

NVRM_EXPORT IOReturn nvrm_kpi_unmap_gpu_va_range(NVRMOpenAdapter *adapter,
                                                 NVRMVASpaceHandle *vaspace,
                                                 NVRMVaRangeHandle *vaRange,
                                                 uint64_t gpuVa,
                                                 uint64_t sizeBytes);

NVRM_EXPORT IOReturn nvrm_kpi_map_gpu_va(NVRMOpenAdapter *adapter,
                                         NVRMVASpaceHandle *vaspace,
                                         NVRMMemoryHandle *memory,
                                         uint64_t fixedGpuVa,
                                         uint64_t offsetBytes,
                                         uint64_t sizeBytes,
                                         uint32_t flags,
                                         uint64_t *outGpuVa);

NVRM_EXPORT void nvrm_kpi_unmap_gpu_va(NVRMOpenAdapter *adapter,
                                       NVRMVASpaceHandle *vaspace,
                                       NVRMMemoryHandle *memory,
                                       uint64_t gpuVa);

NVRM_EXPORT IOReturn nvrm_kpi_unmap_gpu_va_checked(NVRMOpenAdapter *adapter,
                                                   NVRMVASpaceHandle *vaspace,
                                                   NVRMMemoryHandle *memory,
                                                   uint64_t gpuVa);

NVRM_EXPORT IOReturn nvrm_kpi_channel_alloc(NVRMOpenAdapter *adapter,
                                            const NVRMChannelCreateParams *params,
                                            NVRMChannelHandle **outChannel,
                                            NVRMChannelInfo *outInfo);

NVRM_EXPORT void nvrm_kpi_channel_free(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel);

NVRM_EXPORT IOReturn nvrm_kpi_channel_interlock(NVRMChannelHandle *channel, uint64_t *outGpuVa);

NVRM_EXPORT void nvrm_kpi_channel_kick_doorbell(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t gpPut);

// Offline means synchronous preemption succeeded but the replacement is unavailable.
// Any other failure leaves the previous channel's access unresolved.
NVRM_EXPORT IOReturn nvrm_kpi_channel_reset(NVRMOpenAdapter *adapter,
                                            NVRMChannelHandle *channel,
                                            uint32_t resetReason,
                                            uint32_t *outGpGet);

#define NVRM_CHANNEL_PRIORITY_LOW 0U
#define NVRM_CHANNEL_PRIORITY_MEDIUM 1U
#define NVRM_CHANNEL_PRIORITY_HIGH 2U

NVRM_EXPORT IOReturn nvrm_kpi_channel_set_priority(NVRMOpenAdapter *adapter,
                                                   NVRMChannelHandle *channel,
                                                   uint32_t priorityLevel);

NVRM_EXPORT bool nvrm_kpi_channel_get_error(NVRMOpenAdapter *adapter,
                                            NVRMChannelHandle *channel,
                                            uint32_t *outErrorCode);

NVRM_EXPORT IOReturn nvrm_kpi_read_ptimer(NVRMOpenAdapter *adapter, uint64_t *outGpuNs);

#define NVRM_TELEMETRY_VALID_PSTATE (1U << 0)
#define NVRM_TELEMETRY_VALID_CLOCKS (1U << 1)
#define NVRM_TELEMETRY_VALID_TEMP (1U << 2)
#define NVRM_TELEMETRY_VALID_POWER (1U << 3)
#define NVRM_TELEMETRY_VALID_UTIL (1U << 4)
#define NVRM_TELEMETRY_VALID_VRAM (1U << 5)
#define NVRM_TELEMETRY_VALID_THROTTLE (1U << 6)
#ifdef DEBUG
#define NVRM_TELEMETRY_NOTEBOOK_DIAGNOSTICS (1U << 7)
#endif

typedef struct NVRMGpuTelemetry {
    uint32_t validMask;
    uint32_t currentPstate;
    uint32_t gpcClkKHz;
    uint32_t dramClkKHz;
    int32_t gpuTempMilliC;
    uint32_t avgPowerMilliW;
    uint32_t instPowerMilliW;
    uint32_t policyTgpMilliW;
    uint32_t enforcedLimitMilliW;
    uint32_t requestedLimitMilliW;
    uint32_t gpuUtilPct;
    uint32_t memUtilPct;
    uint64_t totalVramBytes;
    uint64_t freeVramBytes;
    uint32_t nvdecUtilPct;
    uint32_t nvencUtilPct;
    uint32_t throttleReasons;
    uint32_t reserved;
} NVRMGpuTelemetry;

NVRM_EXPORT bool nvrm_kpi_get_power_source(NVRMOpenAdapter *adapter, bool *outAcPlugged, bool *outBatteryPresent);

NVRM_EXPORT IOReturn nvrm_kpi_get_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry);

#ifdef DEBUG
NVRM_EXPORT bool nvrm_kpi_get_bar1_usage(
    NVRMOpenAdapter *adapter, uint64_t *reserved, uint64_t *total, uint64_t *available, uint64_t *largest);
#endif

NVRM_EXPORT IOReturn nvrm_kpi_get_live_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry);

typedef void (*NVRMPmHookFn)(void *context);
typedef void (*NVRMResumeHookFn)(void *context, bool vramPreserved);

NVRM_EXPORT IOReturn nvrm_kpi_register_pm_hooks(NVRMOpenAdapter *adapter,
                                                NVRMPmHookFn preSuspend,
                                                NVRMResumeHookFn postResume,
                                                void *context);

NVRM_EXPORT void nvrm_kpi_unregister_pm_hooks(NVRMOpenAdapter *adapter, void *context);

NVRM_EXPORT IOReturn nvrm_kpi_power_resume(NVRMOpenAdapter *adapter);

NVRM_EXPORT IOReturn nvrm_kpi_register_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context);

NVRM_EXPORT void nvrm_kpi_unregister_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context);

NVRM_EXPORT IOReturn nvrm_kpi_display_get_head_for_framebuffer(NVRMOpenAdapter *adapter,
                                                               const void *ioFramebuffer,
                                                               uint32_t *outHeadIndex);

NVRM_EXPORT IOReturn nvrm_kpi_display_get_head_info(NVRMOpenAdapter *adapter,
                                                    uint32_t headIndex,
                                                    NVRMDisplayHeadInfo *outInfo);

NVRM_EXPORT IOReturn nvrm_kpi_display_surface_create(NVRMOpenAdapter *adapter,
                                                     const NVRMDisplaySurfaceDesc *desc,
                                                     NVRMDisplaySurfaceHandle **outSurface);

NVRM_EXPORT void nvrm_kpi_display_surface_retain(NVRMDisplaySurfaceHandle *surface);

NVRM_EXPORT void nvrm_kpi_display_surface_destroy(NVRMOpenAdapter *adapter, NVRMDisplaySurfaceHandle *surface);

NVRM_EXPORT IOReturn nvrm_kpi_display_flip_ex(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequestEx *req);

NVRM_EXPORT uint64_t nvrm_kpi_display_get_completed_flip_seq(NVRMOpenAdapter *adapter, uint32_t headIndex);

NVRM_EXPORT IOReturn nvrm_kpi_display_register_head_cb(NVRMOpenAdapter *adapter,
                                                       uint32_t headIndex,
                                                       NVRMDisplayHeadEventFn callback,
                                                       void *context);

NVRM_EXPORT void nvrm_kpi_display_unregister_head_cb(NVRMOpenAdapter *adapter,
                                                     uint32_t headIndex,
                                                     NVRMDisplayHeadEventFn callback,
                                                     void *context);

#ifdef __cplusplus
}
#endif

#endif
