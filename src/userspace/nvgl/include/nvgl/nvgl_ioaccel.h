//
// nvgl_ioaccel.h
// NVGLDriver - Pure C IOAccelerator transport directly to NVGeForce.kext (zero Metal)
//

#ifndef NVGL_IOACCEL_H
#define NVGL_IOACCEL_H

#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurfaceRef.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvair2nir/nvair2nir.h"
#include "nvmtl/nvmtl_hw.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NVGLDevice NVGLDevice;
typedef struct NVGLBuffer NVGLBuffer;
typedef struct NVGLCommandQueue NVGLCommandQueue;
typedef struct NVGLDrawable NVGLDrawable;

typedef struct NVGLBuffer {
    void *ioaccel_res;
    uint32_t resource_id;
    uint64_t gpu_va;
    void *cpu_ptr;
    size_t size;
    bool is_vram;
    bool is_block_linear;
    bool is_iosurface;
    IOSurfaceRef iosurface;
} NVGLBuffer;

typedef struct NVGLDrawableInfo {
    uint32_t window_mode;
    uint32_t reserved;
    uint32_t width;
    uint32_t height;
    uint32_t surface_width;
    uint32_t surface_height;
    uint32_t extra[4];
} NVGLDrawableInfo;

// Open NVAccelerator directly via IOKit + IOAccelerator.framework (no Metal.framework).
NVGLDevice *nvgl_device_create(io_service_t accelerator_port_or_null);
void nvgl_device_destroy(NVGLDevice *dev);

const NVAirDeviceDesc *nvgl_device_get_air_desc(const NVGLDevice *dev);
const NVMTLDeviceInfo *nvgl_device_get_hw_info(const NVGLDevice *dev);
const char *nvgl_device_get_chip_name(const NVGLDevice *dev);
uint64_t nvgl_device_get_registry_id(const NVGLDevice *dev);
uint32_t nvgl_device_get_vram_mb(const NVGLDevice *dev);
uint32_t nvgl_device_get_channel_reset_gen(const NVGLDevice *dev);

// NVGeForce.kext extended resource flags (matches NVDisplayAndMemory.hpp kNVResArgsMagic = 0x4E565231).
#define NVGL_RES_FLAG_DEPTH_Z16    (1u << 3)
#define NVGL_RES_FLAG_DEPTH_Z24S8  (1u << 4)
#define NVGL_RES_FLAG_DEPTH_Z32F   (1u << 5)
#define NVGL_RES_FLAG_DEPTH_Z32FS8 (1u << 6)
#define NVGL_RES_FLAG_STENCIL_S8   (1u << 7)

// Allocate sysmem (CPU+GPU mapped, type=0x00) or VRAM (type=0x40) GPU buffers directly on NVGeForce.kext.
bool nvgl_buffer_alloc(NVGLDevice *dev, size_t size, bool vram, bool write_combined, NVGLBuffer *out);
bool nvgl_buffer_alloc_ex(NVGLDevice *dev, size_t size, bool vram, bool write_combined, uint32_t nv_flags, NVGLBuffer *out);
// Wrap an existing IOSurface (e.g. window backing or CGLTexImageIOSurface2D) directly via type=0x82.
bool nvgl_buffer_from_iosurface(NVGLDevice *dev, IOSurfaceRef surf, uint32_t plane, NVGLBuffer *out);
void nvgl_buffer_free(NVGLBuffer *buf);

// Native WindowServer / IOAccelerator GL drawable (zero Metal).
NVGLDrawable *nvgl_drawable_create(NVGLDevice *dev);
void nvgl_drawable_destroy(NVGLDrawable *drawable);
int32_t nvgl_drawable_set_surface(NVGLDrawable *drawable,
                                  uint32_t sid,
                                  uint64_t mode,
                                  uint32_t color_depth_mode,
                                  uint32_t face,
                                  uint32_t level,
                                  uint32_t is_volatile,
                                  uint32_t fixed_source,
                                  uint32_t scale_options,
                                  uint32_t scaled_width,
                                  uint32_t scaled_height,
                                  NVGLDrawableInfo *out_info);
IOSurfaceRef nvgl_drawable_lookup_iosurface(NVGLDrawable *drawable, uint32_t index);
void nvgl_drawable_clear(NVGLDrawable *drawable);
void nvgl_drawable_set_swap_interval(NVGLDrawable *drawable, int32_t interval, int32_t limit);
void nvgl_drawable_set_swap_rect(NVGLDrawable *drawable, int32_t x, int32_t y, int32_t w, int32_t h);

// Create a command queue directly on NVGeForce.kext (IOAccelCommandQueue).
NVGLCommandQueue *nvgl_queue_create(NVGLDevice *dev);
void nvgl_queue_destroy(NVGLCommandQueue *q);

// Submit one or more NVIDIA GPFIFO pushbuffer segments + referenced resources directly via
// IOAccelCommandQueueSubmitCommandBuffers asynchronously (returns monotonic sequence > 0, or 0 on error).
uint64_t nvgl_queue_submit_async(NVGLCommandQueue *q,
                                 const NVMTLGpfifoWireEntry *entries,
                                 uint32_t entry_count,
                                 const NVGLBuffer *const *read_bufs,
                                 uint32_t read_count,
                                 const NVGLBuffer *const *write_bufs,
                                 uint32_t write_count,
                                 uint32_t submit_flags);

// Wait until the given sequence number (or all submitted work if seq == 0) has completed on the GPU.
bool nvgl_queue_wait_seq(NVGLCommandQueue *q, uint64_t seq);
bool nvgl_queue_wait_idle(NVGLCommandQueue *q);
uint64_t nvgl_queue_get_submitted_seq(NVGLCommandQueue *q);
uint64_t nvgl_queue_get_completed_seq(NVGLCommandQueue *q);

// Submit and wait synchronously for GPU completion.
bool nvgl_queue_submit_and_wait(NVGLCommandQueue *q,
                                const NVMTLGpfifoWireEntry *entries,
                                uint32_t entry_count,
                                const NVGLBuffer *const *read_bufs,
                                uint32_t read_count,
                                const NVGLBuffer *const *write_bufs,
                                uint32_t write_count,
                                uint32_t submit_flags);

#ifdef __cplusplus
}
#endif

#endif // NVGL_IOACCEL_H
