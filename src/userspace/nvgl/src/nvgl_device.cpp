//
// nvgl_device.cpp
// NVGLDriver - Library lifecycle, Device, RendererInfo, PixelFormat, ShareGroup
// Directly backed by NVGeForce.kext via IOAccelerator.framework (zero Metal)
//

#include "nvgl/nvgl_internal.h"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <sys/stat.h>

NVGLLibraryState g_nvgl_lib = {
    .lock = PTHREAD_MUTEX_INITIALIZER,
    .initialized = false,
    .display_mask = 0,
    .accelerators = {0},
    .flush_surface_cb = nullptr,
    .set_surface_cb = nullptr,
};

int g_nvgl_debug_cached = -1;

extern "C" bool nvgl_debug_enabled(void) {
    if (__builtin_expect(g_nvgl_debug_cached < 0, 0)) {
        const char *env = getenv("NVGL_DEBUG");
        g_nvgl_debug_cached = (env && env[0] && env[0] != '0') ? 1 : 0;
    }
    return g_nvgl_debug_cached != 0;
}

static inline void wr_u8(uint8_t *p, size_t off, uint8_t v) {
    p[off] = v;
}
static inline void wr_u16(uint8_t *p, size_t off, uint16_t v) {
    memcpy(p + off, &v, sizeof(v));
}
static inline void wr_u32(uint8_t *p, size_t off, uint32_t v) {
    memcpy(p + off, &v, sizeof(v));
}
static inline void wr_u64(uint8_t *p, size_t off, uint64_t v) {
    memcpy(p + off, &v, sizeof(v));
}

static uint32_t first_bit_index(uint32_t mask) {
    if (mask == 0) {
        return 0;
    }
    return (uint32_t)__builtin_ctz(mask);
}

// ============================================================================
// Library Initialization & Termination
// ============================================================================

extern "C" NVGL_EXPORT void gldInitializeLibrary(const uint32_t *accelerators,
                                                 uint8_t *unused_flags,
                                                 uint32_t display_mask,
                                                 GLDFlushSurfaceFn flush_surface_cb,
                                                 GLDSetSurfaceFn set_surface_cb) {
    (void)unused_flags;
    pthread_mutex_lock(&g_nvgl_lib.lock);
    g_nvgl_lib.initialized = true;
    g_nvgl_lib.display_mask = display_mask ? display_mask : 0x1u;
    g_nvgl_lib.flush_surface_cb = flush_surface_cb;
    g_nvgl_lib.set_surface_cb = set_surface_cb;
    memset(g_nvgl_lib.accelerators, 0, sizeof(g_nvgl_lib.accelerators));
    if (accelerators) {
        for (uint32_t i = 0; i < 32; ++i) {
            if (display_mask & (1u << i)) {
                g_nvgl_lib.accelerators[i] = accelerators[i];
            }
        }
    }
    pthread_mutex_unlock(&g_nvgl_lib.lock);
    NVGL_LOG("gldInitializeLibrary(display_mask=0x%x, flush_cb=%p, set_cb=%p)",
             display_mask,
             (void *)flush_surface_cb,
             (void *)set_surface_cb);
}

extern "C" NVGL_EXPORT void gldTerminateLibrary(void) {
    pthread_mutex_lock(&g_nvgl_lib.lock);
    g_nvgl_lib.initialized = false;
    g_nvgl_lib.flush_surface_cb = nullptr;
    g_nvgl_lib.set_surface_cb = nullptr;
    pthread_mutex_unlock(&g_nvgl_lib.lock);
    NVGL_LOG("gldTerminateLibrary()");
}

extern "C" NVGL_EXPORT uint32_t gldGetVersion(int *major, int *minor, int *revision, int *renderer_id) {
    if (major) {
        *major = 4;
    }
    if (minor) {
        *minor = 1;
    }
    if (revision) {
        *revision = 17;
    }
    if (renderer_id) {
        // Use standard macOS GPU plugin renderer ID class (compatible with GLEngine checks)
        *renderer_id = 0x00007f00;
    }
    NVGL_LOG("gldGetVersion -> 4.1.17 id=0x7f00");
    return (g_nvgl_lib.display_mask != 0) ? 1u : 1u;
}

// Supported OpenCL image format table exposed via GLDDeviceConfigRec +0x168/+0x170
// Exact 81-entry layout matching AppleMetalOpenGLRenderer
typedef struct GLDImageFormatRec {
    uint32_t cld_order;
    uint32_t cld_type;
} GLDImageFormatRec;

static const GLDImageFormatRec kSupportedCLImageFormats[81] = {
    // CL_R (1) x 12 types
    {1u, 1u}, {1u, 2u}, {1u, 3u}, {1u, 4u}, {1u, 8u}, {1u, 9u},
    {1u, 10u}, {1u, 11u}, {1u, 12u}, {1u, 13u}, {1u, 14u}, {1u, 15u},
    // CL_RG (3) x 12 types
    {3u, 1u}, {3u, 2u}, {3u, 3u}, {3u, 4u}, {3u, 8u}, {3u, 9u},
    {3u, 10u}, {3u, 11u}, {3u, 12u}, {3u, 13u}, {3u, 14u}, {3u, 15u},
    // CL_A (2) x 12 types
    {2u, 1u}, {2u, 2u}, {2u, 3u}, {2u, 4u}, {2u, 8u}, {2u, 9u},
    {2u, 10u}, {2u, 11u}, {2u, 12u}, {2u, 13u}, {2u, 14u}, {2u, 15u},
    // CL_RA (4) x 12 types
    {4u, 1u}, {4u, 2u}, {4u, 3u}, {4u, 4u}, {4u, 8u}, {4u, 9u},
    {4u, 10u}, {4u, 11u}, {4u, 12u}, {4u, 13u}, {4u, 14u}, {4u, 15u},
    // CL_RGBA (6) x 12 types
    {6u, 1u}, {6u, 2u}, {6u, 3u}, {6u, 4u}, {6u, 8u}, {6u, 9u},
    {6u, 10u}, {6u, 11u}, {6u, 12u}, {6u, 13u}, {6u, 14u}, {6u, 15u},
    // BGRA/UNORM8, ARGB/UNORM8
    {7u, 3u}, {8u, 3u},
    // INTENSITY (9) x {3, 4, 14, 15}
    {9u, 3u}, {9u, 4u}, {9u, 14u}, {9u, 15u},
    // RGB (5) x {7, 3, 4, 14, 15}
    {5u, 7u}, {5u, 3u}, {5u, 4u}, {5u, 14u}, {5u, 15u},
    // RGBx (13) x {3, 4, 14, 15}
    {13u, 3u}, {13u, 4u}, {13u, 14u}, {13u, 15u},
    // 1RGB (16) x {3, 11}
    {16u, 3u}, {16u, 11u},
    // BGR1 (17) x {3, 11}
    {17u, 3u}, {17u, 11u},
    // DEPTH (19) x {4, 15}
    {19u, 4u}, {19u, 15u},
};

static_assert(sizeof(kSupportedCLImageFormats) / sizeof(kSupportedCLImageFormats[0]) == 81,
              "kSupportedCLImageFormats must contain exactly 81 entries");

extern "C" NVAirCompiler *nvgl_device_get_air_compiler(NVGLDeviceRec *dev) {
    if (!dev) {
        return nullptr;
    }
    NVAirCompiler *compiler = __atomic_load_n(&dev->air_compiler, __ATOMIC_ACQUIRE);
    if (__builtin_expect(compiler != nullptr, 1)) {
        return compiler;
    }
    pthread_mutex_lock(&dev->air_lock);
    compiler = dev->air_compiler;
    if (!compiler) {
        compiler = nvair_compiler_create_for_device(&dev->air_desc);
        __atomic_store_n(&dev->air_compiler, compiler, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&dev->air_lock);
    return compiler;
}

// ============================================================================
// Device Creation & Destruction
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateDevice(void **out_dev, uint32_t display_mask, void *dev_cfg_raw) {
    if (!out_dev) {
        return NVGL_CGL_BAD_VALUE;
    }
    *out_dev = nullptr;

    uint32_t idx = first_bit_index(display_mask);
    io_service_t accel_port = MACH_PORT_NULL;
    pthread_mutex_lock(&g_nvgl_lib.lock);
    if (idx < 32) {
        accel_port = (io_service_t)g_nvgl_lib.accelerators[idx];
    }
    pthread_mutex_unlock(&g_nvgl_lib.lock);

    NVGLDevice *io_dev = nvgl_device_create(accel_port);
    if (!io_dev && accel_port != MACH_PORT_NULL) {
        // Fallback: lookup NVAccelerator directly via IOKit
        io_dev = nvgl_device_create(MACH_PORT_NULL);
    }
    if (!io_dev) {
        NVGL_LOG("gldCreateDevice FAILED: cannot open NVAccelerator");
        return 0x2721;
    }

    NVGLDeviceRec *dev = (NVGLDeviceRec *)calloc(1, sizeof(NVGLDeviceRec));
    if (!dev) {
        nvgl_device_destroy(io_dev);
        return NVGL_CGL_BAD_ALLOC;
    }

    dev->ioaccel_dev = io_dev;
    dev->accelerator_port = accel_port;
    dev->air_compiler = nullptr;
    pthread_mutex_init(&dev->air_lock, nullptr);
    pthread_mutex_init(&dev->drawable_lock, nullptr);
    pthread_mutex_init(&dev->ctx_lock, nullptr);
    pthread_mutex_init(&dev->buf_pool_lock, nullptr);
    pthread_mutex_init(&dev->cl_slab_lock, nullptr);
    pthread_mutex_init(&dev->blit_lock, nullptr);
    dev->hw_info = *nvgl_device_get_hw_info(io_dev);
    dev->air_desc = *nvgl_device_get_air_desc(io_dev);
    dev->pp_compiler = nvpp_compiler_create(&dev->air_desc);
    dev->display_mask = display_mask ? display_mask : (g_nvgl_lib.display_mask ? g_nvgl_lib.display_mask : 1u);
    dev->device_index = idx;
    dev->renderer_id = (idx << 24) + 0x01007f00u;
    dev->registry_id = nvgl_device_get_registry_id(io_dev);
    dev->vram_mb = nvgl_device_get_vram_mb(io_dev);
    if (dev->vram_mb == 0) {
        dev->vram_mb = 2048;
    }

    const char *chip = nvgl_device_get_chip_name(io_dev);
    if (chip && chip[0]) {
        snprintf(dev->chip_name, sizeof(dev->chip_name), "%s", chip);
    } else {
        snprintf(dev->chip_name, sizeof(dev->chip_name), "NVIDIA GPU (NVDriver Native)");
    }
    snprintf(dev->vendor_name, sizeof(dev->vendor_name), "NVIDIA Corporation");
    snprintf(dev->version_suffix, sizeof(dev->version_suffix), "NVDriver Native 1.0");
    snprintf(dev->device_short, sizeof(dev->device_short), "NVDriver");
    snprintf(dev->cl_driver_version, sizeof(dev->cl_driver_version), "1.2 1.0");
    snprintf(dev->cl_device_profile, sizeof(dev->cl_device_profile), "FULL_PROFILE");
    snprintf(dev->cl_device_version, sizeof(dev->cl_device_version), "OpenCL 1.2 ");
    snprintf(dev->cl_opencl_c_version, sizeof(dev->cl_opencl_c_version), "OpenCL C 1.2 ");
    snprintf(dev->cl_extensions,
             sizeof(dev->cl_extensions),
             "cl_APPLE_SetMemObjectDestructor cl_APPLE_ContextLoggingFunctions cl_APPLE_clut "
             "cl_APPLE_query_kernel_names cl_APPLE_gl_sharing cl_khr_gl_event cl_khr_fp64 "
             "cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics "
             "cl_khr_local_int32_base_atomics cl_khr_local_int32_extended_atomics "
             "cl_khr_byte_addressable_store cl_khr_image2d_from_buffer");

    // Disk .nvsass shader cache directory (skip sandbox/system /var/empty)
    const char *home = getenv("HOME");
    if (home && home[0] == '/' && strcmp(home, "/var/empty") != 0) {
        char base_caches[256];
        snprintf(base_caches, sizeof(base_caches), "%s/Library/Caches", home);
        (void)mkdir(base_caches, 0755);
        snprintf(dev->shader_cache_dir, sizeof(dev->shader_cache_dir), "%s/com.lzhoang2801.NVGLDriver", base_caches);
        if (mkdir(dev->shader_cache_dir, 0755) != 0 && errno != EEXIST) {
            dev->shader_cache_dir[0] = '\0';
        }
    }

    *out_dev = dev;

    // Populate GLDDeviceConfigRec (verified against AppleMetalOpenGLRenderer _gldCreateDevice + OpenCL GLD ABI)
    if (dev_cfg_raw) {
        uint8_t *cfg = (uint8_t *)dev_cfg_raw;
        uint64_t vram_bytes = (uint64_t)dev->vram_mb * 1024ull * 1024ull;
        uint32_t sm_count = dev->hw_info.tpc_count ? (uint32_t)dev->hw_info.tpc_count * 2u : 16u;
        wr_u32(cfg, 0x00, 0u);
        wr_u8(cfg, 0x04, 1u);
        wr_u8(cfg, 0x06, 1u);
        wr_u32(cfg, 0x10, sm_count);
        wr_u32(cfg, 0x14, 8u);
        // +0x18..+0x2c: PREFERRED/NATIVE_VECTOR_WIDTH_{CHAR,SHORT,INT,LONG,FLOAT,DOUBLE} = {1,1,1,1,1,1}
        wr_u32(cfg, 0x18, 1u);
        wr_u32(cfg, 0x1c, 1u);
        wr_u32(cfg, 0x20, 1u);
        wr_u32(cfg, 0x24, 1u);
        wr_u32(cfg, 0x28, 1u);
        wr_u32(cfg, 0x2c, 1u);
        wr_u32(cfg, 0x30, 0u);
        wr_u32(cfg, 0x34, 1680u);
        wr_u64(cfg, 0x38, 0x00000001000003e8ull);
        wr_u32(cfg, 0x40, 0x40u);
        wr_u32(cfg, 0x44, 0x10u);
        wr_u32(cfg, 0x48, 0x10u);
        wr_u32(cfg, 0x4c, 0x20u);
        wr_u32(cfg, 0x50, 0x73u); // IMAGE_SUPPORT | ENDIAN_LITTLE | COMPILER_AVAILABLE | bit6 (discrete GPU: HOST_UNIFIED_MEMORY=0)
        wr_u32(cfg, 0x54, 2u);    // CL_READ_WRITE_CACHE
        wr_u64(cfg, 0x58, 3145728ull); // 3 MB L2 cache
        wr_u32(cfg, 0x60, 128u);  // cacheline size
        wr_u32(cfg, 0x64, 128u);  // MAX_READ_IMAGE_ARGS
        wr_u32(cfg, 0x68, 8u);    // MAX_WRITE_IMAGE_ARGS
        wr_u32(cfg, 0x6c, 8u);    // MAX_CONSTANT_ARGS
        wr_u64(cfg, 0x70, 65536ull); // MAX_CONSTANT_BUFFER_SIZE
        wr_u64(cfg, 0x78, 0x0000000200000001ull); // +0x78=CL_EXEC_KERNEL(1), +0x7c=CL_QUEUE_PROFILING_ENABLE(2)
        wr_u32(cfg, 0x80, 0xbeu); // SINGLE_FP_CONFIG
        wr_u32(cfg, 0x84, 0x3fu); // DOUBLE_FP_CONFIG
        wr_u64(cfg, 0x88, vram_bytes);
        wr_u64(cfg, 0x90, vram_bytes / 4u);
        wr_u32(cfg, 0x98, 4096u); // MEM_BASE_ADDR_ALIGN (bits)
        wr_u32(cfg, 0x9c, 128u);  // MIN_DATA_TYPE_ALIGN_SIZE (bytes)
        wr_u64(cfg, 0xa8, 65536ull); // IMAGE_MAX_BUFFER_SIZE
        wr_u64(cfg, 0xb0, 2048ull);  // IMAGE_MAX_ARRAY_SIZE
        wr_u64(cfg, 0xb8, 0u);
        wr_u64(cfg, 0xc0, 0x100000ull); // PRINTF_BUFFER_SIZE
        wr_u64(cfg, 0xc8, 1024ull);     // MAX_PARAMETER_SIZE
        wr_u64(cfg, 0xd0, 80ull);       // PROFILING_TIMER_RESOLUTION (ns)
        wr_u64(cfg, 0xd8, 49152ull);    // LOCAL_MEM_SIZE (48 KB)
        wr_u64(cfg, 0xe0, 0x0000000300000001ull); // +0xe0=CL_LOCAL(1), +0xe4=MAX_WORK_ITEM_DIMENSIONS(3)
        wr_u64(cfg, 0xe8, 1024ull);     // MAX_WORK_GROUP_SIZE
        wr_u64(cfg, 0xf0, 1024ull);     // MAX_WORK_ITEM_SIZES[0]
        wr_u64(cfg, 0xf8, 1024ull);     // MAX_WORK_ITEM_SIZES[1]
        wr_u64(cfg, 0x100, 64ull);      // MAX_WORK_ITEM_SIZES[2]
        wr_u64(cfg, 0x108, 16384ull);   // IMAGE2D_MAX_WIDTH
        wr_u64(cfg, 0x110, 16384ull);   // IMAGE2D_MAX_HEIGHT
        wr_u64(cfg, 0x118, 2048ull);    // IMAGE3D_MAX_WIDTH
        wr_u64(cfg, 0x120, 2048ull);    // IMAGE3D_MAX_HEIGHT
        wr_u64(cfg, 0x128, 2048ull);    // IMAGE3D_MAX_DEPTH
        wr_u64(cfg, 0x130, (uint64_t)(uintptr_t)dev->chip_name);
        wr_u64(cfg, 0x138, (uint64_t)(uintptr_t)dev->vendor_name);
        wr_u64(cfg, 0x140, (uint64_t)(uintptr_t)dev->cl_driver_version);
        wr_u64(cfg, 0x148, (uint64_t)(uintptr_t)dev->cl_device_profile);
        wr_u64(cfg, 0x150, (uint64_t)(uintptr_t)dev->cl_device_version);
        wr_u64(cfg, 0x158, (uint64_t)(uintptr_t)dev->cl_opencl_c_version);
        wr_u64(cfg, 0x160, (uint64_t)(uintptr_t)dev->cl_extensions);
        wr_u64(cfg, 0x168, (uint64_t)(uintptr_t)kSupportedCLImageFormats);
        wr_u32(cfg, 0x170, (uint32_t)(sizeof(kSupportedCLImageFormats) / sizeof(kSupportedCLImageFormats[0])));
        wr_u64(cfg, 0x188, 16384ull);
    }

    NVGL_LOG("gldCreateDevice OK: %s (sm_%u, chipset=0x%x, vram=%uMB, regID=0x%llx, renderer=0x%x)",
             dev->chip_name,
             dev->hw_info.sm,
             dev->hw_info.chipset,
             dev->vram_mb,
             (unsigned long long)dev->registry_id,
             dev->renderer_id);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyDevice(void *dev_raw) {
    NVGLDeviceRec *dev = (NVGLDeviceRec *)dev_raw;
    if (!dev) {
        return NVGL_CGL_NO_ERROR;
    }
    NVGL_LOG("gldDestroyDevice(%p)", dev_raw);
    if (dev->air_compiler) {
        nvair_compiler_destroy(dev->air_compiler);
        dev->air_compiler = nullptr;
    }
    if (dev->pp_compiler) {
        nvpp_compiler_destroy(dev->pp_compiler);
        dev->pp_compiler = nullptr;
    }
    pthread_mutex_lock(&dev->drawable_lock);
    for (int i = 0; i < NVGL_MAX_REG_DRAWABLES; ++i) {
        if (dev->reg_drawables[i].front_iosurf) {
            CFRelease(dev->reg_drawables[i].front_iosurf);
            dev->reg_drawables[i].front_iosurf = nullptr;
        }
    }
    pthread_mutex_unlock(&dev->drawable_lock);
    if (dev->blit_shaders_ready) {
        nvgl_buffer_free(&dev->blit_vs_buf);
        nvgl_buffer_free(&dev->blit_fs_buf);
        dev->blit_shaders_ready = false;
    }
    pthread_mutex_lock(&dev->buf_pool_lock);
    for (uint32_t i = 0; i < dev->buf_pool_count; ++i) {
        nvgl_buffer_free(&dev->buf_pool[i]);
    }
    dev->buf_pool_count = 0;
    for (uint32_t i = 0; i < dev->vram_buf_pool_count; ++i) {
        nvgl_buffer_free(&dev->vram_buf_pool[i]);
    }
    dev->vram_buf_pool_count = 0;
    pthread_mutex_unlock(&dev->buf_pool_lock);
    pthread_mutex_lock(&dev->cl_slab_lock);
    for (uint32_t i = 0; i < dev->cl_shader_slab_count; ++i) {
        nvgl_buffer_free(&dev->cl_shader_slabs[i]);
    }
    dev->cl_shader_slab_count = 0;
    dev->cl_shader_slab_off = 0;
    pthread_mutex_unlock(&dev->cl_slab_lock);
    if (dev->ioaccel_dev) {
        nvgl_device_destroy(dev->ioaccel_dev);
        dev->ioaccel_dev = nullptr;
    }
    pthread_mutex_destroy(&dev->blit_lock);
    pthread_mutex_destroy(&dev->cl_slab_lock);
    pthread_mutex_destroy(&dev->buf_pool_lock);
    pthread_mutex_destroy(&dev->ctx_lock);
    pthread_mutex_destroy(&dev->drawable_lock);
    pthread_mutex_destroy(&dev->air_lock);
    free(dev);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Renderer Info & Device Strings
// ============================================================================

extern "C" NVGL_EXPORT int gldPopulateRendererInfo(void *dev_raw, void *info_raw) {
    NVGLDeviceRec *dev = (NVGLDeviceRec *)dev_raw;
    if (!dev || !info_raw) {
        return NVGL_CGL_BAD_VALUE;
    }
    uint8_t *info = (uint8_t *)info_raw;
    memset(info, 0, 0x88);

    wr_u64(info, 0x00, 0u);
    wr_u32(info, 0x08, dev->renderer_id);
    wr_u32(info, 0x0c, 0x7e71fu); // accelerated, compliant, online, window, full-screen, pbuffer, etc.
    wr_u32(info, 0x10, 0xdu);     // single + double buffer + stereo-capable flags
    // Color/accum/depth/stencil mode masks (exact match to AppleMetalOpenGLRenderer)
    wr_u32(info, 0x14, 0x0a848000u);
    wr_u32(info, 0x18, 0x08000000u);
    wr_u32(info, 0x1c, 0x00001001u);
    wr_u32(info, 0x20, 0x00000081u);
    wr_u32(info, 0x24, dev->display_mask);
    wr_u32(info, 0x28, 0x00010002u); // max sample buffers / samples
    wr_u16(info, 0x2c, 8u);          // max samples
    wr_u8(info, 0x2e, 1u);
    wr_u32(info, 0x30, 3u);
    wr_u32(info, 0x34, (uint32_t)(dev->registry_id & 0xffffffffu));
    wr_u32(info, 0x38, (uint32_t)(dev->registry_id >> 32));
    wr_u32(info, 0x4c, dev->vram_mb);
    wr_u32(info, 0x54, dev->vram_mb);

    NVGL_LOG("gldPopulateRendererInfo -> id=0x%x vram=%uMB mask=0x%x",
             dev->renderer_id,
             dev->vram_mb,
             dev->display_mask);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT const char *gldGetDeviceString(void *dev_raw, uint32_t name) {
    NVGLDeviceRec *dev = (NVGLDeviceRec *)dev_raw;
    if (!dev) {
        return nullptr;
    }
    switch (name) {
        case GL_VENDOR: // 0x1f00
            return dev->vendor_name;
        case GL_RENDERER: // 0x1f01
            return dev->chip_name;
        case GL_VERSION: // 0x1f02 (GLEngine prepends "4.1 " or "2.1 ")
            return dev->version_suffix;
        case GL_EXTENSIONS: // 0x1f03 (synthesized by GLEngine from config masks)
            return nullptr;
        case 0x1f04:
            return dev->chip_name;
        case 0x1f05:
            return dev->device_short;
        default:
            return nullptr;
    }
}

// ============================================================================
// Pixel Format Selection
// ============================================================================

extern "C" NVGL_EXPORT int gldChoosePixelFormat(void **out_pf, const int *attribs) {
    if (!out_pf) {
        return NVGL_CGL_BAD_VALUE;
    }
    *out_pf = nullptr;

    // Parse CGL pixel format attributes to construct matching hardware pixel format descriptors
    bool want_double = false;
    bool want_window = true;
    bool want_float = false;
    bool want_rgba16f = false;
    int req_color_size = 24;
    int req_alpha_size = 8;
    int req_depth_size = 0;
    int req_stencil_size = 0;
    int req_sample_buffers = 0;
    int req_samples = 0;
    uint32_t req_display_mask = g_nvgl_lib.display_mask ? g_nvgl_lib.display_mask : 1u;

    if (attribs) {
        for (int i = 0; attribs[i] != 0; ++i) {
            int attr = attribs[i];
            switch (attr) {
                case 5: // kCGLPFADoubleBuffer
                    want_double = true;
                    break;
                case 8: // kCGLPFAColorSize
                    req_color_size = attribs[++i];
                    break;
                case 11: // kCGLPFAAlphaSize
                    req_alpha_size = attribs[++i];
                    break;
                case 12: // kCGLPFADepthSize
                    req_depth_size = attribs[++i];
                    break;
                case 13: // kCGLPFAStencilSize
                    req_stencil_size = attribs[++i];
                    break;
                case 14: // kCGLPFAAccumSize
                    ++i;
                    break;
                case 55: // kCGLPFASampleBuffers
                    req_sample_buffers = attribs[++i];
                    break;
                case 56: // kCGLPFASamples
                    req_samples = attribs[++i];
                    break;
                case 58: // kCGLPFAColorFloat
                    want_float = true;
                    want_rgba16f = true;
                    break;
                case 70: // kCGLPFARendererID
                    ++i;
                    break;
                case 80: // kCGLPFAWindow (deprecated/ignored)
                    want_window = true;
                    break;
                case 84: // kCGLPFADisplayMask
                    req_display_mask = (uint32_t)attribs[++i];
                    break;
                case 99:  // kCGLPFAOpenGLProfile
                case 100: // kCGLPFARemotePBuffer / etc.
                case 75:  // kCGLPFABackingStore
                case 53:  // kCGLPFAAuxBuffers
                case 54:  // kCGLPFAAuxDepthStencil
                case 101: // kCGLPFATripleBuffer
                    if (attr == 99 || attr == 53) {
                        ++i;
                    }
                    break;
                default:
                    // Boolean attributes (kCGLPFAAccelerated=73, kCGLPFANoRecovery=72,
                    // kCGLPFAAllowOfflineRenderers=96, kCGLPFAClosestPolicy=74, etc.) take no arg.
                    break;
            }
        }
    }

    (void)want_window;
    (void)req_alpha_size;

    uint32_t color_mode = 0x00008000u; // BGRA8_UNORM (default WindowServer IOSurface format)
    if (want_float || want_rgba16f || req_color_size >= 64) {
        color_mode = 0x02000000u;
    }

    uint32_t depth_mode = (req_depth_size > 0) ? 0x00001000u : 0x00000001u;
    uint32_t stencil_mode = (req_stencil_size > 0) ? 0x00000080u : 0x00000001u;

    // Emit 2 pixel format nodes: preferred (exact requested depth/stencil/double) + default BGRA8/D24S8
    const size_t count = 2;
    NVGLPixelFormatNode *nodes = (NVGLPixelFormatNode *)calloc(count, sizeof(NVGLPixelFormatNode));
    if (!nodes) {
        return NVGL_CGL_BAD_ALLOC;
    }

    uint32_t idx = first_bit_index(req_display_mask);
    uint32_t rid = (idx << 24) + 0x01007f00u;

    uint32_t base_mode = 0x0017c517u; // includes bit 0x2 (window)
    if (__builtin_popcount(req_display_mask) > 1) {
        base_mode |= 0x00000200u;
    }
    uint32_t base_aux = want_double ? 0x00000008u : 0x00000000u;

    for (size_t k = 0; k < count; ++k) {
        NVGLPixelFormatNode *n = &nodes[k];
        n->next = (k + 1 < count) ? &nodes[k + 1] : nullptr;
        n->renderer_id = rid;
        n->mode_flags = base_mode;
        n->aux_flags = base_aux;
        n->color_mode = (k == 0) ? color_mode : 0x00040000u;
        n->accum_mode = 0x80000000u;
        n->depth_mode = depth_mode;
        n->stencil_mode = stencil_mode;
        n->aux_buffers = 0;
        n->sample_buffers = (uint16_t)(req_sample_buffers > 0 ? req_sample_buffers : 0);
        n->samples = (uint16_t)(req_samples > 0 ? req_samples : 0);
        n->sample_count = (uint16_t)(req_samples > 0 ? req_samples : 0);
        n->sample_alpha = 0;
        n->flag30 = 0;
        n->flag31 = 0;
        n->display_mask = req_display_mask ? req_display_mask : 1u;
    }

    *out_pf = nodes;
    NVGL_LOG("gldChoosePixelFormat -> mode=0x%x aux=0x%x color=0x%x depth=0x%x stencil=0x%x mask=0x%x",
             nodes[0].mode_flags,
             nodes[0].aux_flags,
             nodes[0].color_mode,
             nodes[0].depth_mode,
             nodes[0].stencil_mode,
             nodes[0].display_mask);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyPixelFormat(void *pf) {
    free(pf);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// ShareGroup Lifecycle
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateShareGroup(void *dev_raw, void **out_sg, void *gl_share_state) {
    if (!dev_raw || !out_sg) {
        return NVGL_CGL_BAD_VALUE;
    }
    NVGLShareGroupRec *sg = (NVGLShareGroupRec *)calloc(1, sizeof(NVGLShareGroupRec));
    if (!sg) {
        return NVGL_CGL_BAD_ALLOC;
    }
    sg->dev = (NVGLDeviceRec *)dev_raw;
    sg->gl_share_state = gl_share_state;
    pthread_mutex_init(&sg->lock, nullptr);
    *out_sg = sg;
    NVGL_LOG("gldCreateShareGroup(dev=%p) -> %p", dev_raw, (void *)sg);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyShareGroup(void *sg_raw) {
    NVGLShareGroupRec *sg = (NVGLShareGroupRec *)sg_raw;
    if (!sg) {
        return NVGL_CGL_NO_ERROR;
    }
    NVGL_LOG("gldDestroyShareGroup(%p)", sg_raw);
    pthread_mutex_destroy(&sg->lock);
    free(sg);
    return NVGL_CGL_NO_ERROR;
}
