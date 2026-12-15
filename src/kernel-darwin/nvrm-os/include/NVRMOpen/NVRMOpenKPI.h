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
extern "C" {
#endif

#ifndef NVRM_EXPORT
#define NVRM_EXPORT __attribute__((visibility("default")))
#endif

#define NVRM_OPEN_KPI_VERSION 10U

#define NVRM_EVENT_MASK_FIFO_COMPLETE (1U << 0)
#define NVRM_EVENT_MASK_DISPLAY_HOTPLUG (1U << 1)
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
} NVRMGpuClassTable;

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
    uint8_t isExternalGpu;
    uint8_t displayConnectedMask;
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
    NVRMGpuClassTable classes;
    char chipName[64];
    uint16_t chipset;
} NVRMGpuInfo;

typedef struct NVRMOpenAdapter NVRMOpenAdapter;
typedef struct NVRMChannelHandle NVRMChannelHandle;
typedef struct NVRMMemoryHandle NVRMMemoryHandle;
typedef struct NVRMVASpaceHandle NVRMVASpaceHandle;
typedef struct NVRMDisplaySurfaceHandle NVRMDisplaySurfaceHandle;

struct NvKmsKapiFunctionsTable;
struct NvKmsKapiDevice;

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

#define NVRM_DISPLAY_FLIP_FLAG_COMMIT (1U << 0)
#define NVRM_DISPLAY_FLIP_FLAG_TEARING (1U << 1)
#define NVRM_DISPLAY_FLIP_FLAG_BLOCK_LINEAR (1U << 2)
#define NVRM_DISPLAY_FLIP_LOG2_Y_SHIFT 8U
#define NVRM_DISPLAY_FLIP_LOG2_Y_MASK 0x0FU

typedef enum NVRMDisplayPixelFormat {
    NVRM_DISPLAY_FMT_A8R8G8B8 = 0,
    NVRM_DISPLAY_FMT_X8R8G8B8 = 1,
    NVRM_DISPLAY_FMT_A2B10G10R10 = 2,
    NVRM_DISPLAY_FMT_A2R10G10B10 = 3,
    NVRM_DISPLAY_FMT_A8B8G8R8 = 4,
    NVRM_DISPLAY_FMT_X8B8G8R8 = 5,
    NVRM_DISPLAY_FMT_RF16GF16BF16AF16 = 6,
    NVRM_DISPLAY_FMT_Y8_V8U8_420 = 7,
    NVRM_DISPLAY_FMT_Y10_V10U10_420 = 8,
    NVRM_DISPLAY_FMT_X2B10G10R10_XR = 9,
} NVRMDisplayPixelFormat;

typedef enum NVRMDisplayBlendMode {
    NVRM_DISPLAY_BLEND_OPAQUE = 0,
    NVRM_DISPLAY_BLEND_PREMULT_ALPHA = 1,
    NVRM_DISPLAY_BLEND_NON_PREMULT_ALPHA = 2,
} NVRMDisplayBlendMode;

typedef enum NVRMDisplayColorSpace {
    NVRM_DISPLAY_CS_NONE = 0,
    NVRM_DISPLAY_CS_BT601 = 1,
    NVRM_DISPLAY_CS_BT709 = 2,
    NVRM_DISPLAY_CS_BT2020 = 3,
    NVRM_DISPLAY_CS_SCRGB = 4,
} NVRMDisplayColorSpace;

typedef enum NVRMDisplayHeadEventType {
    NVRM_DISPLAY_EVENT_FLIP_OCCURRED = 1,
    NVRM_DISPLAY_EVENT_VBLANK = 2,
    NVRM_DISPLAY_EVENT_HOTPLUG = 3,
    NVRM_DISPLAY_EVENT_MODESET = 4,
} NVRMDisplayHeadEventType;

typedef void (*NVRMDisplayHeadEventFn)(void *context, uint32_t headIndex, uint32_t eventType, uint64_t data);

typedef struct NVRMDisplaySurfaceDesc {
    uint32_t width;
    uint32_t height;
    uint32_t pixelFormat; // NVRMDisplayPixelFormat
    uint32_t planeCount;  // 1 or 2
    uint32_t planeOffsets[2];
    uint32_t planePitches[2];
    uint8_t blockLinear;
    uint8_t log2GobsPerBlockY;
    uint8_t genericMemory;
    uint8_t reserved;
    NVRMMemoryHandle *rmMemory;
    const uint64_t *pagePhysAddrs;
    uint32_t pageCount;
} NVRMDisplaySurfaceDesc;

static inline bool nvrmDisplaySurfaceFits(const NVRMDisplaySurfaceDesc *desc, uint32_t flags, uint64_t bytes) {
    const uint32_t required = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_SCANOUT | NVRM_MEM_FLAG_CONTIGUOUS;
    const uint32_t forbidden = NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_COMPRESSED | NVRM_MEM_FLAG_DEPTH_MASK;
    if (desc->pagePhysAddrs || desc->pageCount) {
        if (desc->rmMemory ||
            !desc->pagePhysAddrs ||
            !desc->pageCount ||
            desc->pageCount >= (1U << 20) ||
            flags != NVRM_MEM_FLAG_SYSMEM ||
            bytes > ((uint64_t)desc->pageCount << 12)) {
            return false;
        }
    } else if ((flags & required) != required || (flags & forbidden) != 0U) {
        return false;
    }
    if (desc->planeCount != 1U ||
        desc->planeOffsets[0] != 0U ||
        desc->width == 0U ||
        desc->width > UINT16_MAX ||
        desc->height == 0U ||
        desc->height > UINT16_MAX ||
        desc->pixelFormat > NVRM_DISPLAY_FMT_X2B10G10R10_XR ||
        desc->pixelFormat == NVRM_DISPLAY_FMT_Y8_V8U8_420 ||
        desc->pixelFormat == NVRM_DISPLAY_FMT_Y10_V10U10_420) {
        return false;
    }
    const uint32_t bpp = desc->pixelFormat == NVRM_DISPLAY_FMT_RF16GF16BF16AF16 ? 8U : 4U;
    const uint32_t pitch = desc->planePitches[0];
    const bool tiled = (flags & NVRM_MEM_FLAG_BLOCK_LINEAR) != 0U;
    if (pitch < desc->width * bpp ||
        (pitch & (tiled ? 63U : 255U)) != 0U ||
        (pitch >> 6) > 8191U ||
        desc->blockLinear != tiled ||
        desc->genericMemory != tiled ||
        desc->log2GobsPerBlockY > (tiled ? 5U : 0U)) {
        return false;
    }
    const uint32_t rows = tiled ? (8U << desc->log2GobsPerBlockY) : 1U;
    const uint32_t padded = (desc->height + rows - 1U) & ~(rows - 1U);
    return (uint64_t)pitch * padded <= bytes;
}

typedef struct NVRMDisplayHeadInfo {
    uint32_t headIndex;
    uint8_t active;
    uint8_t connected;
    uint8_t vrrSupported;
    uint8_t vrrEnabled;
    uint32_t width;
    uint32_t height;
    uint32_t refreshHzMilli;
    uint32_t maxCursorSize;
    uint32_t numLayers;
    uint32_t numDisplaySemaphores;
    uint8_t olutSupported;
    uint8_t ilutSupported;
    uint16_t reserved;
    uint32_t olutVssSegments;
    uint32_t olutEntries;
    uint32_t ilutVssSegments;
    uint32_t ilutEntries;
} NVRMDisplayHeadInfo;

typedef struct NVRMDisplayCscMatrix {
    // S3.16 fixed-point 3x4 color space conversion matrix (1.0 == 0x10000).
    int32_t m[3][4];
} NVRMDisplayCscMatrix;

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
    uint8_t surfaceAlpha;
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
    uint8_t swapRB;
    uint8_t colorRangeFull;
    uint8_t colorSpace; // NVRMDisplayColorSpace
    uint8_t inputLinear;
    uint8_t useDisplaySemaphore;
    uint8_t reserved;
    uint32_t displaySemaphoreIndex;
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
    bool *outVrrFlip;
    void *readerOwner; // Optional OSObject retained through head quiescence.
} NVRMDisplayFlipRequestEx;

typedef struct NVRMDisplayFlipRequest {
    uint32_t headIndex;
    uint32_t width;
    uint32_t height;
    uint32_t pitch;
    uint32_t pixelFormat;
    uint32_t flags;
    const uint64_t *pagePhysAddrs;
    uint32_t pageCount;
    NVRMMemoryHandle *rmMemory;
} NVRMDisplayFlipRequest;

NVRM_EXPORT uint32_t nvrm_kpi_get_version(void);

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_bdf(uint32_t domain,
                                                            uint8_t bus,
                                                            uint8_t device,
                                                            uint8_t function);

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_index(uint32_t gpuIndex);

NVRM_EXPORT IOReturn nvrm_kpi_get_gpu_info(NVRMOpenAdapter *adapter, NVRMGpuInfo *outInfo);

NVRM_EXPORT uint8_t nvrm_kpi_get_display_connected_mask(NVRMOpenAdapter *adapter);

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

NVRM_EXPORT IOReturn nvrm_kpi_import_phys_memory(NVRMOpenAdapter *adapter,
                                                 const uint64_t *pagePhysAddrs,
                                                 uint32_t pageCount,
                                                 uint32_t flags,
                                                 NVRMMemoryHandle **outHandle);

NVRM_EXPORT IOReturn nvrm_kpi_import_phys_memory_owned(NVRMOpenAdapter *adapter,
                                                       uint64_t *pagePhysAddrs,
                                                       uint32_t pageCount,
                                                       uint32_t flags,
                                                       NVRMMemoryHandle **outHandle);

NVRM_EXPORT void nvrm_kpi_retain_memory(NVRMMemoryHandle *handle);

NVRM_EXPORT void nvrm_kpi_release_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

NVRM_EXPORT void nvrm_kpi_free_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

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

typedef struct NVRMGpuTelemetry {
    uint32_t validMask;
    uint32_t currentPstate;
    uint32_t gpcClkKHz;
    uint32_t dramClkKHz;
    int32_t gpuTempMilliC;
    uint32_t avgPowerMilliW;
    uint32_t powerLimitMilliW;
    uint32_t gpuUtilPct;
    uint32_t memUtilPct;
    uint64_t totalVramBytes;
    uint64_t freeVramBytes;
} NVRMGpuTelemetry;

NVRM_EXPORT void nvrm_kpi_get_power_source(NVRMOpenAdapter *adapter, bool *outAcPlugged, bool *outBatteryPresent);

NVRM_EXPORT IOReturn nvrm_kpi_get_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry);

#ifdef DEBUG
NVRM_EXPORT bool nvrm_kpi_get_bar1_usage(
    NVRMOpenAdapter *adapter, uint64_t *reserved, uint64_t *total, uint64_t *available, uint64_t *largest);
#endif

NVRM_EXPORT IOReturn nvrm_kpi_get_live_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry);

typedef void (*NVRMPmHookFn)(void *context);

NVRM_EXPORT IOReturn nvrm_kpi_register_pm_hooks(NVRMOpenAdapter *adapter,
                                                NVRMPmHookFn preSuspend,
                                                NVRMPmHookFn postResume,
                                                void *context);

NVRM_EXPORT void nvrm_kpi_unregister_pm_hooks(NVRMOpenAdapter *adapter, void *context);

NVRM_EXPORT IOReturn nvrm_kpi_power_suspend(NVRMOpenAdapter *adapter);

NVRM_EXPORT IOReturn nvrm_kpi_power_resume(NVRMOpenAdapter *adapter);

NVRM_EXPORT IOReturn nvrm_kpi_register_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context);

NVRM_EXPORT void nvrm_kpi_unregister_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context);

NVRM_EXPORT IOReturn nvrm_kpi_get_nvkms_kapi(NVRMOpenAdapter *adapter,
                                             const struct NvKmsKapiFunctionsTable **outTable,
                                             struct NvKmsKapiDevice **outDevice);

NVRM_EXPORT IOReturn nvrm_kpi_display_flip(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req);

NVRM_EXPORT bool nvrm_kpi_display_is_flip_pending(NVRMOpenAdapter *adapter, uint32_t headIndex);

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

NVRM_EXPORT bool nvrm_kpi_display_semaphore_try_init(NVRMOpenAdapter *adapter, uint32_t semIndex);

NVRM_EXPORT void nvrm_kpi_display_semaphore_signal(NVRMOpenAdapter *adapter, uint32_t semIndex);

NVRM_EXPORT void nvrm_kpi_display_semaphore_cancel(NVRMOpenAdapter *adapter, uint32_t semIndex);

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
