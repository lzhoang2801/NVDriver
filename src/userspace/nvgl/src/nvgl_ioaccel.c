//
// nvgl_ioaccel.c
// NVGLDriver - Pure C IOAccelerator transport directly to NVGeForce.kext (zero Metal)
//

#include "nvgl/nvgl_ioaccel.h"
#include "../../../NVGpuCapabilities.h"

#include <Block.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <errno.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

typedef void *IOAccelDeviceRef;
typedef void *IOAccelSharedRef;
typedef void *IOAccelCommandQueueRef;
typedef void *IOAccelResourceRef;
typedef void *IOAccelGLDrawableRef;

typedef struct {
    uint64_t mode;
    uint32_t sid;
    uint32_t color_depth_mode;
    uint32_t face;
    uint32_t level;
    uint32_t is_volatile;
    uint32_t fixed_source;
    uint32_t scale_options;
    uint32_t scaled_width;
    uint32_t scaled_height;
    uint32_t pad2c;
} NVGLIOAccelSetDrawableArgs;

_Static_assert(sizeof(NVGLIOAccelSetDrawableArgs) == 0x30, "SetDrawableArgs must be 0x30 bytes");
_Static_assert(sizeof(NVGLDrawableInfo) == 0x28, "NVGLDrawableInfo must be 0x28 bytes");

typedef struct {
    uint32_t type;
    uint32_t cache_mode;
    uint16_t plane_width;
    uint16_t plane_height;
    uint32_t plane_pitch;
    uint32_t pad10[4];
    uint8_t version_tag;
    uint8_t pad21[3];
    uint32_t flags;
    uint64_t alignment;
    uint64_t map_address;
    uint64_t map_length;
    uint32_t surface_id;
    uint32_t surface_plane;
    uint64_t surface_flags;
    uint64_t virtual_size;
    uint64_t resident_size;
    uint64_t extra;
} NVGLIOAccelNewResourceArgs;

typedef struct {
    NVGLIOAccelNewResourceArgs base;
    uint32_t nv_magic;
    uint32_t nv_flags;
    uint64_t nv_reserved;
} NVGLIOAccelNewResourceArgsEx;

_Static_assert(sizeof(NVGLIOAccelNewResourceArgs) == 0x68, "NewResourceArgs must be 0x68 bytes");
_Static_assert(sizeof(NVGLIOAccelNewResourceArgsEx) == 0x78, "NewResourceArgsEx must be 0x78 bytes");

typedef struct {
    uint32_t resource_id[6];
    uint64_t resource_sizes[6];
    uint16_t resource_flags[6];
    uint16_t next_group;
    uint16_t count;
} __attribute__((packed)) NVGLIOAccelResourceGroup;

_Static_assert(sizeof(NVGLIOAccelResourceGroup) == 0x58, "IOAccelResourceGroup must be 0x58 bytes");

typedef struct {
    uint64_t trace_id;
    uint32_t segment_count;
    uint32_t length; // bit 31 (0x80000000) marks final header in shmem
} NVGLIOAccelSegmentListHeader;

_Static_assert(sizeof(NVGLIOAccelSegmentListHeader) == 0x10, "IOAccelSegmentListHeader must be 0x10 bytes");

typedef struct {
    uint64_t encoder_trace_id;
    uint32_t kernel_commands_start_offset;
    uint32_t kernel_commands_end_offset;
    uint32_t total_resources;
    uint32_t resource_group_count;
} NVGLIOAccelSegmentResourceListHeader;

_Static_assert(sizeof(NVGLIOAccelSegmentResourceListHeader) == 0x18,
               "IOAccelSegmentResourceListHeader must be 0x18 bytes");

typedef struct {
    uint32_t cmd_buf_shmem_id;
    uint32_t seg_list_shmem_id;
    void (^notify_scheduled)(void);
    void (^notify_completed)(void);
} NVGLIOAccelSubmitCmd;

_Static_assert(sizeof(NVGLIOAccelSubmitCmd) == 0x18, "IOAccelSubmitCmd must be 0x18 bytes");

typedef struct {
    uint32_t version;
    uint32_t count;
    NVGLIOAccelSubmitCmd cmds[1];
} NVGLIOAccelSubmitArgs;

typedef struct NVGLIOAccelAPI {
    void *handle;
    IOAccelDeviceRef (*deviceCreate)(io_service_t);
    void (*deviceRelease)(IOAccelDeviceRef);
    IOReturn (*deviceGetConfig64)(IOAccelDeviceRef, uint32_t *, uint32_t *, uint64_t *, uint64_t *, uint32_t *);
    IOAccelSharedRef (*sharedCreate)(IOAccelDeviceRef);
    void (*sharedRelease)(IOAccelSharedRef);
    IOReturn (*sharedCreateDeviceShmem)(IOAccelSharedRef, uint32_t, void **, uint32_t *, uint32_t *);
    IOReturn (*sharedDestroyDeviceShmem)(IOAccelSharedRef, uint32_t);
    IOAccelCommandQueueRef (*commandQueueCreate)(IOAccelSharedRef);
    void (*commandQueueRelease)(IOAccelCommandQueueRef);
    IOReturn (*commandQueueSetDispatchQueue)(IOAccelCommandQueueRef, dispatch_queue_t);
    IOReturn (*commandQueueSubmitCommandBuffers)(IOAccelCommandQueueRef, const NVGLIOAccelSubmitArgs *);
    IOAccelResourceRef (*resourceCreate)(IOAccelSharedRef, const void *, size_t);
    void (*resourceRelease)(IOAccelResourceRef);
    uint64_t (*resourceGetGPUVirtualAddress)(IOAccelResourceRef);
    void *(*resourceGetDataBytes)(IOAccelResourceRef);
    uint64_t (*resourceGetDataSize)(IOAccelResourceRef);
    bool (*resourceGetInfo)(IOAccelResourceRef, void *, size_t);
    IOAccelGLDrawableRef (*glDrawableCreate)(IOAccelDeviceRef);
    void (*glDrawableRelease)(IOAccelGLDrawableRef);
    IOReturn (*glDrawableSetDrawable)(IOAccelGLDrawableRef, const void *, size_t, void *, size_t);
    IOReturn (*glDrawableLookupIOSurfaceFromIndex)(IOAccelGLDrawableRef, uint32_t, IOSurfaceRef *);
    IOReturn (*glDrawableClearDrawable)(IOAccelGLDrawableRef);
    IOReturn (*glDrawableSetSwapInterval)(IOAccelGLDrawableRef, int32_t, int32_t);
    IOReturn (*glDrawableSetSwapRect)(IOAccelGLDrawableRef, int32_t, int32_t, int32_t, int32_t);
} NVGLIOAccelAPI;

static NVGLIOAccelAPI g_ioa;
static dispatch_once_t g_ioa_once;

static const NVGLIOAccelAPI *load_ioaccel_api(void) {
    dispatch_once(&g_ioa_once, ^{
        void *h = dlopen("/System/Library/PrivateFrameworks/IOAccelerator.framework/IOAccelerator", RTLD_NOW);
        if (!h) {
            return;
        }
        g_ioa.handle = h;
        g_ioa.deviceCreate = dlsym(h, "IOAccelDeviceCreate");
        g_ioa.deviceRelease = dlsym(h, "IOAccelDeviceRelease");
        g_ioa.deviceGetConfig64 = dlsym(h, "IOAccelDeviceGetConfig64");
        g_ioa.sharedCreate = dlsym(h, "IOAccelSharedCreate");
        g_ioa.sharedRelease = dlsym(h, "IOAccelSharedRelease");
        g_ioa.sharedCreateDeviceShmem = dlsym(h, "IOAccelSharedCreateDeviceShmem");
        g_ioa.sharedDestroyDeviceShmem = dlsym(h, "IOAccelSharedDestroyDeviceShmem");
        g_ioa.commandQueueCreate = dlsym(h, "IOAccelCommandQueueCreate");
        g_ioa.commandQueueRelease = dlsym(h, "IOAccelCommandQueueRelease");
        g_ioa.commandQueueSetDispatchQueue = dlsym(h, "IOAccelCommandQueueSetDispatchQueue");
        g_ioa.commandQueueSubmitCommandBuffers = dlsym(h, "IOAccelCommandQueueSubmitCommandBuffers");
        g_ioa.resourceCreate = dlsym(h, "IOAccelResourceCreate");
        g_ioa.resourceRelease = dlsym(h, "IOAccelResourceRelease");
        g_ioa.resourceGetGPUVirtualAddress = dlsym(h, "IOAccelResourceGetGPUVirtualAddress");
        g_ioa.resourceGetDataBytes = dlsym(h, "IOAccelResourceGetDataBytes");
        g_ioa.resourceGetDataSize = dlsym(h, "IOAccelResourceGetDataSize");
        g_ioa.resourceGetInfo = dlsym(h, "IOAccelResourceGetInfo");
        g_ioa.glDrawableCreate = dlsym(h, "IOAccelGLDrawableCreate");
        g_ioa.glDrawableRelease = dlsym(h, "IOAccelGLDrawableRelease");
        g_ioa.glDrawableSetDrawable = dlsym(h, "IOAccelGLDrawableSetDrawable");
        g_ioa.glDrawableLookupIOSurfaceFromIndex = dlsym(h, "IOAccelGLDrawableLookupIOSurfaceFromIndex");
        g_ioa.glDrawableClearDrawable = dlsym(h, "IOAccelGLDrawableClearDrawable");
        g_ioa.glDrawableSetSwapInterval = dlsym(h, "IOAccelGLDrawableSetSwapInterval");
        g_ioa.glDrawableSetSwapRect = dlsym(h, "IOAccelGLDrawableSetSwapRect");
    });
    return g_ioa.deviceCreate ? &g_ioa : NULL;
}

static uint32_t read_ioreg_u32(io_service_t port, CFStringRef key, uint32_t fallback) {
    CFTypeRef val = IORegistryEntryCreateCFProperty(port, key, kCFAllocatorDefault, 0);
    if (!val) {
        return fallback;
    }
    uint32_t out = fallback;
    if (CFGetTypeID(val) == CFNumberGetTypeID()) {
        int64_t n = 0;
        if (CFNumberGetValue((CFNumberRef)val, kCFNumberSInt64Type, &n)) {
            out = (uint32_t)n;
        }
    }
    CFRelease(val);
    return out;
}

static void read_ioreg_str(io_service_t port, CFStringRef key, char *dst, size_t cap, const char *fallback) {
    snprintf(dst, cap, "%s", fallback);
    CFTypeRef val = IORegistryEntryCreateCFProperty(port, key, kCFAllocatorDefault, 0);
    if (!val) {
        return;
    }
    if (CFGetTypeID(val) == CFStringGetTypeID()) {
        CFStringGetCString((CFStringRef)val, dst, (CFIndex)cap, kCFStringEncodingUTF8);
    }
    CFRelease(val);
}

static uint32_t read_ioreg_parent_u32(io_service_t port, CFStringRef key, uint32_t fallback) {
    CFTypeRef val = IORegistryEntrySearchCFProperty(port,
                                                    kIOServicePlane,
                                                    key,
                                                    kCFAllocatorDefault,
                                                    kIORegistryIterateRecursively | kIORegistryIterateParents);
    if (!val) {
        return fallback;
    }
    uint32_t out = fallback;
    if (CFGetTypeID(val) == CFDataGetTypeID() && CFDataGetLength((CFDataRef)val) >= 4) {
        CFDataGetBytes((CFDataRef)val, CFRangeMake(0, 4), (UInt8 *)&out);
    } else if (CFGetTypeID(val) == CFNumberGetTypeID()) {
        int64_t n = 0;
        if (CFNumberGetValue((CFNumberRef)val, kCFNumberSInt64Type, &n)) {
            out = (uint32_t)n;
        }
    }
    CFRelease(val);
    return out;
}

// Sandbox-safe PCI device-id fallback when macOS app sandboxes (Firefox/Zen/Chrome GPU processes)
// deny custom iokit-get-properties ("NVSMVersion", "NVChipset", etc.) while allowing "device-id".
static bool nvgl_infer_from_pci_device_id(uint32_t dev_id,
                                          uint32_t *out_sm,
                                          uint32_t *out_chipset,
                                          uint32_t *out_tpc,
                                          char *out_name,
                                          size_t name_cap) {
    if (dev_id == 0) {
        return false;
    }
    uint32_t sm = 75u;
    uint32_t chipset = 0x166u;
    uint32_t tpc = 15u;
    const char *name = "NVIDIA GeForce GPU";
    switch (dev_id) {
        // Turing TU102/TU104/TU106/TU116/TU117
        case 0x1e04u: case 0x1e07u: sm = 75u; chipset = 0x162u; tpc = 34u; name = "NVIDIA GeForce RTX 2080 Ti"; break;
        case 0x1e82u: case 0x1e87u: sm = 75u; chipset = 0x164u; tpc = 23u; name = "NVIDIA GeForce RTX 2080"; break;
        case 0x1e81u: case 0x1e84u: sm = 75u; chipset = 0x164u; tpc = 20u; name = "NVIDIA GeForce RTX 2070 SUPER"; break;
        case 0x1f02u: case 0x1f07u: sm = 75u; chipset = 0x166u; tpc = 18u; name = "NVIDIA GeForce RTX 2070"; break;
        case 0x1f06u: case 0x1f47u: sm = 75u; chipset = 0x166u; tpc = 17u; name = "NVIDIA GeForce RTX 2060 SUPER"; break;
        case 0x1f08u: case 0x1e89u: case 0x1f03u: sm = 75u; chipset = 0x166u; tpc = 15u; name = "NVIDIA GeForce RTX 2060"; break;
        case 0x2182u: case 0x2184u: case 0x2187u: case 0x21c4u: sm = 75u; chipset = 0x168u; tpc = 12u; name = "NVIDIA GeForce GTX 1660"; break;
        case 0x1f82u: case 0x1f91u: sm = 75u; chipset = 0x167u; tpc = 7u; name = "NVIDIA GeForce GTX 1650"; break;
        // Ampere GA102/GA104/GA106/GA107
        case 0x2204u: case 0x2203u: sm = 86u; chipset = 0x172u; tpc = 41u; name = "NVIDIA GeForce RTX 3090"; break;
        case 0x2206u: case 0x2208u: case 0x2216u: sm = 86u; chipset = 0x172u; tpc = 34u; name = "NVIDIA GeForce RTX 3080"; break;
        case 0x2484u: case 0x2488u: case 0x2482u: sm = 86u; chipset = 0x174u; tpc = 23u; name = "NVIDIA GeForce RTX 3070"; break;
        case 0x2486u: case 0x2489u: sm = 86u; chipset = 0x174u; tpc = 19u; name = "NVIDIA GeForce RTX 3060 Ti"; break;
        case 0x2503u: case 0x2504u: sm = 86u; chipset = 0x176u; tpc = 14u; name = "NVIDIA GeForce RTX 3060"; break;
        case 0x2507u: case 0x2582u: case 0x2584u: sm = 86u; chipset = 0x177u; tpc = 10u; name = "NVIDIA GeForce RTX 3050"; break;
        // Ada Lovelace AD102/AD103/AD104/AD106/AD107
        case 0x2684u: sm = 89u; chipset = 0x192u; tpc = 64u; name = "NVIDIA GeForce RTX 4090"; break;
        case 0x2704u: case 0x2702u: sm = 89u; chipset = 0x193u; tpc = 38u; name = "NVIDIA GeForce RTX 4080"; break;
        case 0x2782u: case 0x2783u: case 0x2786u: sm = 89u; chipset = 0x194u; tpc = 23u; name = "NVIDIA GeForce RTX 4070"; break;
        case 0x2803u: case 0x2805u: sm = 89u; chipset = 0x196u; tpc = 17u; name = "NVIDIA GeForce RTX 4060 Ti"; break;
        case 0x2882u: sm = 89u; chipset = 0x197u; tpc = 12u; name = "NVIDIA GeForce RTX 4060"; break;
        default:
            if (dev_id >= 0x1e00u && dev_id <= 0x21ffu) {
                sm = 75u; chipset = (dev_id >= 0x2180u) ? 0x168u : ((dev_id >= 0x1f00u) ? 0x166u : 0x164u); tpc = 16u;
                name = "NVIDIA GeForce RTX 20 Series";
            } else if (dev_id >= 0x2200u && dev_id <= 0x25ffu) {
                sm = 86u; chipset = (dev_id >= 0x2500u) ? 0x176u : ((dev_id >= 0x2400u) ? 0x174u : 0x172u); tpc = 20u;
                name = "NVIDIA GeForce RTX 30 Series";
            } else if (dev_id >= 0x2600u && dev_id <= 0x29ffu) {
                sm = 89u; chipset = (dev_id >= 0x2800u) ? 0x196u : ((dev_id >= 0x2700u) ? 0x194u : 0x192u); tpc = 24u;
                name = "NVIDIA GeForce RTX 40 Series";
            } else if (dev_id >= 0x2b00u && dev_id <= 0x2fffu) {
                sm = 120u; chipset = 0x1b2u; tpc = 32u;
                name = "NVIDIA GeForce RTX 50 Series";
            } else {
                return false;
            }
            break;
    }
    if (out_sm) *out_sm = sm;
    if (out_chipset) *out_chipset = chipset;
    if (out_tpc) *out_tpc = tpc;
    if (out_name && name_cap > 0) snprintf(out_name, name_cap, "%s", name);
    return true;
}

typedef struct NVGLSharedStatusPage {
    uint32_t magic;
    uint32_t version;
    uint32_t channelResetGen;
    uint32_t displayConnectedMask;
    uint32_t ptimerSeq;
    uint32_t reserved;
    uint64_t ptimerCalibHostNs;
    uint64_t ptimerCalibGpuNs;
} NVGLSharedStatusPage;

struct NVGLDevice {
    io_service_t accel_port;
    uint64_t registry_id;
    uint32_t vram_mb;
    IOAccelDeviceRef ioaccel_dev;
    IOAccelSharedRef ioaccel_shared;
    IOAccelResourceRef status_page_res;
    const NVGLSharedStatusPage *status_page;
    NVAirDeviceDesc air_desc;
    NVMTLDeviceInfo hw_info;
    char chip_name[128];
};

struct NVGLDrawable {
    NVGLDevice *dev;
    IOAccelGLDrawableRef ioaccel_drawable;
};

#define NVGL_CQ_SHMEM_SLOTS 64u

typedef struct NVGLCommandQueueSlot {
    void *cmd_shmem_ptr;
    uint32_t cmd_shmem_size;
    uint32_t cmd_shmem_id;
    void *seg_shmem_ptr;
    uint32_t seg_shmem_size;
    uint32_t seg_shmem_id;
    uint64_t pending_seq;
    void (^notify_completed)(void);
} NVGLCommandQueueSlot;

struct NVGLCommandQueue {
    NVGLDevice *dev;
    IOAccelCommandQueueRef ioaccel_cq;
    dispatch_queue_t dispatch_q;
    NVGLCommandQueueSlot slots[NVGL_CQ_SHMEM_SLOTS];
    uint32_t next_slot;
    pthread_mutex_t wait_lock;
    pthread_cond_t wait_cond;
    uint64_t submitted_seq;
    uint64_t completed_seq;
    uint64_t inflight_mask;
};

NVGLDevice *nvgl_device_create(io_service_t accelerator_port_or_null) {
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (!ioa) {
        return NULL;
    }

    io_service_t port = accelerator_port_or_null;
    if (port != IO_OBJECT_NULL) {
        IOObjectRetain(port);
    } else {
        port = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccelerator"));
        if (port == IO_OBJECT_NULL) {
            return NULL;
        }
    }

    NVGLDevice *dev = (NVGLDevice *)calloc(1, sizeof(NVGLDevice));
    if (!dev) {
        IOObjectRelease(port);
        return NULL;
    }
    dev->accel_port = port;
    IORegistryEntryGetRegistryEntryID(port, &dev->registry_id);

    dev->ioaccel_dev = ioa->deviceCreate(port);
    if (!dev->ioaccel_dev) {
        nvgl_device_destroy(dev);
        return NULL;
    }

    dev->ioaccel_shared = ioa->sharedCreate(dev->ioaccel_dev);
    if (!dev->ioaccel_shared) {
        nvgl_device_destroy(dev);
        return NULL;
    }

    // Map kernel NVSharedStatusPage for zero-syscall, sandbox-safe channelResetGen monitoring
    if (ioa->resourceCreate && ioa->resourceGetInfo) {
        NVGLIOAccelNewResourceArgsEx sp_args;
        memset(&sp_args, 0, sizeof(sp_args));
        sp_args.base.type = 0x00u;
        sp_args.base.cache_mode = 0x00u;
        sp_args.base.version_tag = 1u;
        sp_args.base.virtual_size = 4096u;
        sp_args.base.resident_size = 4096u;
        sp_args.nv_magic = 0x4E565231u; // kNVResArgsMagic
        sp_args.nv_flags = (1u << 8);   // kNVResFlagStatusPage
        IOAccelResourceRef sp_res = ioa->resourceCreate(dev->ioaccel_shared, &sp_args, sizeof(sp_args));
        if (sp_res) {
            struct {
                uint32_t magic;
                uint32_t flags;
                uint64_t bar1_va;
                uint64_t size_bytes;
                uint32_t pte_kind;
                uint32_t reserved[5];
            } sp_info;
            memset(&sp_info, 0, sizeof(sp_info));
            if (ioa->resourceGetInfo(sp_res, &sp_info, sizeof(sp_info)) &&
                sp_info.magic == 0x4E564931u &&
                (sp_info.flags & (1u << 4)) != 0u &&
                sp_info.bar1_va != 0u) {
                const NVGLSharedStatusPage *page = (const NVGLSharedStatusPage *)(uintptr_t)sp_info.bar1_va;
                if (page->magic == 0x4E565350u && page->version == 1u) {
                    dev->status_page_res = sp_res;
                    dev->status_page = page;
                } else {
                    ioa->resourceRelease(sp_res);
                }
            } else {
                ioa->resourceRelease(sp_res);
            }
        }
    }

    uint32_t sm = read_ioreg_u32(port, CFSTR("NVSMVersion"), 0u);
    uint32_t chipset = read_ioreg_u32(port, CFSTR("NVChipset"), 0u);
    if (!chipset) {
        chipset = (read_ioreg_u32(port, CFSTR("NVPMCBoot0"), 0u) >> 20) & 0x1ffu;
    }
    uint32_t vram_mb = read_ioreg_u32(port, CFSTR("VRAM,totalMB"), 0u);
    if (!vram_mb && ioa->deviceGetConfig64) {
        uint32_t c_a = 0, c_b = 0, c_e = 0;
        uint64_t c_vram = 0, c_sys = 0;
        if (ioa->deviceGetConfig64(dev->ioaccel_dev, &c_a, &c_b, &c_vram, &c_sys, &c_e) == kIOReturnSuccess && c_vram > 0) {
            vram_mb = (uint32_t)(c_vram >> 20);
        }
    }
    dev->vram_mb = vram_mb ? vram_mb : 2048u;
    read_ioreg_str(port, CFSTR("NVChipName"), dev->chip_name, sizeof(dev->chip_name), "");

    uint32_t cls_gpfifo = read_ioreg_u32(port, CFSTR("NVClassGpfifo"), 0u);
    uint32_t cls_eng3d = read_ioreg_u32(port, CFSTR("NVClassEng3D"), 0u);
    uint32_t cls_compute = read_ioreg_u32(port, CFSTR("NVClassCompute"), 0u);
    uint32_t cls_copy = read_ioreg_u32(port, CFSTR("NVClassCopy"), 0u);
    uint32_t tpc_count = read_ioreg_u32(port, CFSTR("NVTPCCount"), 0u);

    if (sm == 0u || chipset == 0u || cls_eng3d == 0u) {
        uint32_t pci_dev_id = read_ioreg_parent_u32(port, CFSTR("device-id"), 0u);
        uint32_t fb_sm = 0u, fb_chip = 0u, fb_tpc = 0u;
        char fb_name[128] = {0};
        if (nvgl_infer_from_pci_device_id(pci_dev_id, &fb_sm, &fb_chip, &fb_tpc, fb_name, sizeof(fb_name))) {
            if (!sm) sm = fb_sm;
            if (!chipset) chipset = fb_chip;
            if (!tpc_count) tpc_count = fb_tpc;
            if (dev->chip_name[0] == '\0') snprintf(dev->chip_name, sizeof(dev->chip_name), "%s", fb_name);
        }
        const NVGpuProfile *prof = chipset ? nv_gpu_profile_for_chipset((uint16_t)chipset)
                                           : (sm ? nv_gpu_profile((uint8_t)sm) : NULL);
        if (prof) {
            if (!sm) sm = prof->sm;
            if (!chipset) chipset = prof->chipset;
            if (!cls_gpfifo) cls_gpfifo = prof->classes.gpfifo;
            if (!cls_eng3d) cls_eng3d = prof->classes.eng3d;
            if (!cls_compute) cls_compute = prof->classes.compute;
            if (!cls_copy) cls_copy = prof->classes.copy;
            if (!tpc_count) tpc_count = prof->limits.default_tpcs;
        }
    }
    if (dev->chip_name[0] == '\0') {
        snprintf(dev->chip_name, sizeof(dev->chip_name), "NVIDIA GPU");
    }

    dev->air_desc.sm = (uint8_t)sm;
    dev->air_desc.chipset = (uint16_t)chipset;
    dev->air_desc.cls_gpfifo = (uint16_t)cls_gpfifo;
    dev->air_desc.cls_eng3d = (uint16_t)cls_eng3d;
    dev->air_desc.cls_compute = (uint16_t)cls_compute;
    dev->air_desc.cls_copy = (uint16_t)cls_copy;
    dev->air_desc.tpc_count = (uint16_t)tpc_count;
    dev->air_desc.vram_bytes = ((uint64_t)dev->vram_mb) << 20;

    if (!nvmtl_device_info_from_desc(&dev->air_desc, dev->chip_name, &dev->hw_info)) {
        nvgl_device_destroy(dev);
        return NULL;
    }

    return dev;
}

void nvgl_device_destroy(NVGLDevice *dev) {
    if (!dev) {
        return;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (ioa) {
        if (dev->status_page_res) {
            dev->status_page = NULL;
            ioa->resourceRelease(dev->status_page_res);
            dev->status_page_res = NULL;
        }
        if (dev->ioaccel_shared) {
            ioa->sharedRelease(dev->ioaccel_shared);
        }
        if (dev->ioaccel_dev) {
            ioa->deviceRelease(dev->ioaccel_dev);
        }
    }
    if (dev->accel_port != IO_OBJECT_NULL) {
        IOObjectRelease(dev->accel_port);
    }
    free(dev);
}

const NVAirDeviceDesc *nvgl_device_get_air_desc(const NVGLDevice *dev) { return dev ? &dev->air_desc : NULL; }
const NVMTLDeviceInfo *nvgl_device_get_hw_info(const NVGLDevice *dev) { return dev ? &dev->hw_info : NULL; }
const char *nvgl_device_get_chip_name(const NVGLDevice *dev) { return dev ? dev->chip_name : ""; }
uint64_t nvgl_device_get_registry_id(const NVGLDevice *dev) { return dev ? dev->registry_id : 0u; }
uint32_t nvgl_device_get_vram_mb(const NVGLDevice *dev) { return dev ? dev->vram_mb : 2048u; }
uint32_t nvgl_device_get_channel_reset_gen(const NVGLDevice *dev) {
    if (!dev) return 0u;
    if (dev->status_page) {
        return __atomic_load_n(&dev->status_page->channelResetGen, __ATOMIC_ACQUIRE);
    }
    return (dev->accel_port != IO_OBJECT_NULL) ? read_ioreg_u32(dev->accel_port, CFSTR("NVChannelResetGen"), 0u) : 0u;
}

static uint32_t extract_resource_id(IOAccelResourceRef res) {
    if (!res) {
        return 0u;
    }
    const uint8_t *client_shared_ro = NULL;
    memcpy(&client_shared_ro, (const uint8_t *)res + 0x48u, sizeof(client_shared_ro));
    uint32_t res_id = 0u;
    if (client_shared_ro) {
        memcpy(&res_id, client_shared_ro + 0x100u, sizeof(res_id));
    }
    return res_id;
}

bool nvgl_buffer_alloc_ex(NVGLDevice *dev, size_t size, bool vram, bool write_combined, uint32_t nv_flags, NVGLBuffer *out) {
    if (!dev || !out || size == 0) {
        return false;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (!ioa || !dev->ioaccel_shared) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    const size_t aligned = (size + 4095u) & ~((size_t)4095u);

    NVGLIOAccelNewResourceArgsEx args;
    memset(&args, 0, sizeof(args));
    args.base.type = vram ? 0x40u : 0x00u;
    args.base.cache_mode = write_combined ? 0x400u : 0x000u;
    args.base.version_tag = 1u;
    args.base.alignment = 0u;
    args.base.virtual_size = aligned;
    args.base.resident_size = aligned;

    size_t args_size = sizeof(NVGLIOAccelNewResourceArgs);
    if (nv_flags != 0u) {
        args.nv_magic = 0x4E565231u; // kNVResArgsMagic ('NVR1')
        args.nv_flags = nv_flags;
        args.nv_reserved = 0u;
        args_size = sizeof(NVGLIOAccelNewResourceArgsEx);
    }

    IOAccelResourceRef res = ioa->resourceCreate(dev->ioaccel_shared, &args, args_size);
    if (!res) {
        return false;
    }

    out->ioaccel_res = res;
    out->gpu_va = ioa->resourceGetGPUVirtualAddress(res);
    out->cpu_ptr = ioa->resourceGetDataBytes(res);
    out->size = aligned;
    out->is_vram = vram;
    out->is_iosurface = false;
    out->iosurface = NULL;
    out->resource_id = extract_resource_id(res);
    return out->gpu_va != 0u && (vram || out->cpu_ptr != NULL);
}

bool nvgl_buffer_alloc(NVGLDevice *dev, size_t size, bool vram, bool write_combined, NVGLBuffer *out) {
    return nvgl_buffer_alloc_ex(dev, size, vram, write_combined, 0u, out);
}

bool nvgl_buffer_from_iosurface(NVGLDevice *dev, IOSurfaceRef surf, uint32_t plane, NVGLBuffer *out) {
    if (!dev || !surf || !out) {
        return false;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (!ioa || !dev->ioaccel_shared) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    const size_t alloc_size = IOSurfaceGetAllocSize(surf);
    if (alloc_size == 0u) {
        return false;
    }
    const size_t aligned = (alloc_size + 4095u) & ~((size_t)4095u);

    NVGLIOAccelNewResourceArgs args;
    memset(&args, 0, sizeof(args));
    size_t planes = IOSurfaceGetPlaneCount(surf);
    size_t pw = planes ? IOSurfaceGetWidthOfPlane(surf, plane) : IOSurfaceGetWidth(surf);
    size_t ph = planes ? IOSurfaceGetHeightOfPlane(surf, plane) : IOSurfaceGetHeight(surf);
    size_t pbpr = planes ? IOSurfaceGetBytesPerRowOfPlane(surf, plane) : IOSurfaceGetBytesPerRow(surf);
    args.type = 0x82u;
    args.plane_width = (uint16_t)pw;
    args.plane_height = (uint16_t)ph;
    args.plane_pitch = (uint32_t)pbpr;
    args.version_tag = 1u;
    args.surface_id = IOSurfaceGetID(surf);
    args.surface_plane = plane;
    args.virtual_size = aligned;
    args.resident_size = aligned;

    IOAccelResourceRef res = ioa->resourceCreate(dev->ioaccel_shared, &args, sizeof(args));
    if (!res) {
        return false;
    }

    bool is_vram = false;
    bool is_bl = false;
    if (ioa->resourceGetInfo) {
        struct {
            uint32_t magic;
            uint32_t flags;
            uint64_t bar1_va;
            uint64_t size_bytes;
            uint32_t pte_kind;
            uint32_t reserved[5];
        } info;
        memset(&info, 0, sizeof(info));
        if (ioa->resourceGetInfo(res, &info, sizeof(info)) && info.magic == 0x4E564931u) {
            is_vram = (info.flags & (1u << 2)) != 0u;
            is_bl = (info.flags & (1u << 3)) != 0u;
        }
    }

    CFRetain(surf);
    out->ioaccel_res = res;
    out->gpu_va = ioa->resourceGetGPUVirtualAddress(res);
    out->cpu_ptr = NULL;
    out->size = aligned;
    out->is_vram = is_vram;
    out->is_block_linear = is_bl;
    out->is_iosurface = true;
    out->iosurface = surf;
    out->resource_id = extract_resource_id(res);
    return out->gpu_va != 0u && out->resource_id != 0u;
}

void nvgl_buffer_free(NVGLBuffer *buf) {
    if (!buf) {
        return;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (buf->ioaccel_res && ioa && ioa->resourceRelease) {
        ioa->resourceRelease(buf->ioaccel_res);
    }
    if (buf->iosurface) {
        CFRelease(buf->iosurface);
    }
    memset(buf, 0, sizeof(*buf));
}

NVGLDrawable *nvgl_drawable_create(NVGLDevice *dev) {
    if (!dev || !dev->ioaccel_dev) {
        return NULL;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (!ioa || !ioa->glDrawableCreate) {
        return NULL;
    }
    IOAccelGLDrawableRef raw = ioa->glDrawableCreate(dev->ioaccel_dev);
    if (!raw) {
        return NULL;
    }
    NVGLDrawable *d = (NVGLDrawable *)calloc(1, sizeof(NVGLDrawable));
    if (!d) {
        ioa->glDrawableRelease(raw);
        return NULL;
    }
    d->dev = dev;
    d->ioaccel_drawable = raw;
    return d;
}

void nvgl_drawable_destroy(NVGLDrawable *drawable) {
    if (!drawable) {
        return;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (drawable->ioaccel_drawable && ioa && ioa->glDrawableRelease) {
        ioa->glDrawableRelease(drawable->ioaccel_drawable);
    }
    free(drawable);
}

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
                                  NVGLDrawableInfo *out_info) {
    if (!drawable || !drawable->ioaccel_drawable) {
        return -1;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (!ioa || !ioa->glDrawableSetDrawable) {
        return -1;
    }
    NVGLIOAccelSetDrawableArgs args;
    memset(&args, 0, sizeof(args));
    args.mode = mode;
    args.sid = sid;
    args.color_depth_mode = color_depth_mode;
    args.face = face;
    args.level = level;
    args.is_volatile = is_volatile;
    args.fixed_source = fixed_source;
    args.scale_options = scale_options;
    args.scaled_width = scaled_width;
    args.scaled_height = scaled_height;

    NVGLDrawableInfo info;
    memset(&info, 0, sizeof(info));
    IOReturn rc = ioa->glDrawableSetDrawable(drawable->ioaccel_drawable, &args, sizeof(args), &info, sizeof(info));
    if (out_info) {
        *out_info = info;
    }
    return (int32_t)rc;
}

IOSurfaceRef nvgl_drawable_lookup_iosurface(NVGLDrawable *drawable, uint32_t index) {
    if (!drawable || !drawable->ioaccel_drawable) {
        return NULL;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (!ioa || !ioa->glDrawableLookupIOSurfaceFromIndex) {
        return NULL;
    }
    IOSurfaceRef surf = NULL;
    if (ioa->glDrawableLookupIOSurfaceFromIndex(drawable->ioaccel_drawable, index, &surf) != kIOReturnSuccess) {
        return NULL;
    }
    return surf;
}

void nvgl_drawable_clear(NVGLDrawable *drawable) {
    if (!drawable || !drawable->ioaccel_drawable) {
        return;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (ioa && ioa->glDrawableClearDrawable) {
        ioa->glDrawableClearDrawable(drawable->ioaccel_drawable);
    }
}

void nvgl_drawable_set_swap_interval(NVGLDrawable *drawable, int32_t interval, int32_t limit) {
    if (!drawable || !drawable->ioaccel_drawable) {
        return;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (ioa && ioa->glDrawableSetSwapInterval) {
        ioa->glDrawableSetSwapInterval(drawable->ioaccel_drawable, interval, limit);
    }
}

void nvgl_drawable_set_swap_rect(NVGLDrawable *drawable, int32_t x, int32_t y, int32_t w, int32_t h) {
    if (!drawable || !drawable->ioaccel_drawable) {
        return;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (ioa && ioa->glDrawableSetSwapRect) {
        ioa->glDrawableSetSwapRect(drawable->ioaccel_drawable, x, y, w, h);
    }
}

NVGLCommandQueue *nvgl_queue_create(NVGLDevice *dev) {
    if (!dev || !dev->ioaccel_shared) {
        return NULL;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (!ioa) {
        return NULL;
    }

    NVGLCommandQueue *q = (NVGLCommandQueue *)calloc(1, sizeof(NVGLCommandQueue));
    if (!q) {
        return NULL;
    }
    q->dev = dev;
    pthread_mutex_init(&q->wait_lock, NULL);
    pthread_cond_init(&q->wait_cond, NULL);
    q->submitted_seq = 0u;
    q->completed_seq = 0u;
    q->ioaccel_cq = ioa->commandQueueCreate(dev->ioaccel_shared);
    if (!q->ioaccel_cq) {
        pthread_cond_destroy(&q->wait_cond);
        pthread_mutex_destroy(&q->wait_lock);
        free(q);
        return NULL;
    }
    dispatch_queue_attr_t qattr =
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    q->dispatch_q = dispatch_queue_create("com.nvdriver.nvgl.cq", qattr);
    ioa->commandQueueSetDispatchQueue(q->ioaccel_cq, q->dispatch_q);

    for (uint32_t s = 0u; s < NVGL_CQ_SHMEM_SLOTS; ++s) {
        if (ioa->sharedCreateDeviceShmem(dev->ioaccel_shared,
                                         64u * 1024u,
                                         &q->slots[s].cmd_shmem_ptr,
                                         &q->slots[s].cmd_shmem_size,
                                         &q->slots[s].cmd_shmem_id) != kIOReturnSuccess) {
            nvgl_queue_destroy(q);
            return NULL;
        }
        if (ioa->sharedCreateDeviceShmem(dev->ioaccel_shared,
                                         64u * 1024u,
                                         &q->slots[s].seg_shmem_ptr,
                                         &q->slots[s].seg_shmem_size,
                                         &q->slots[s].seg_shmem_id) != kIOReturnSuccess) {
            nvgl_queue_destroy(q);
            return NULL;
        }
        NVGLCommandQueue *q_ptr = q;
        const uint32_t slot_idx = s;
        q->slots[s].notify_completed = Block_copy(^{
            pthread_mutex_lock(&q_ptr->wait_lock);
            q_ptr->inflight_mask &= ~(1ull << slot_idx);
            uint64_t new_done = q_ptr->submitted_seq;
            uint64_t mask = q_ptr->inflight_mask;
            while (mask != 0ull) {
                const unsigned idx = (unsigned)__builtin_ctzll(mask);
                mask &= mask - 1ull;
                const uint64_t pseq = q_ptr->slots[idx].pending_seq;
                if (pseq > 0ull && pseq - 1ull < new_done) {
                    new_done = pseq - 1ull;
                }
            }
            if (new_done > q_ptr->completed_seq) {
                __atomic_store_n(&q_ptr->completed_seq, new_done, __ATOMIC_RELEASE);
            }
            pthread_cond_broadcast(&q_ptr->wait_cond);
            pthread_mutex_unlock(&q_ptr->wait_lock);
        });
    }
    return q;
}

void nvgl_queue_destroy(NVGLCommandQueue *q) {
    if (!q) {
        return;
    }
    nvgl_queue_wait_idle(q);
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (ioa && q->dev && q->dev->ioaccel_shared) {
        for (uint32_t s = 0u; s < NVGL_CQ_SHMEM_SLOTS; ++s) {
            if (q->slots[s].seg_shmem_id) {
                ioa->sharedDestroyDeviceShmem(q->dev->ioaccel_shared, q->slots[s].seg_shmem_id);
            }
            if (q->slots[s].cmd_shmem_id) {
                ioa->sharedDestroyDeviceShmem(q->dev->ioaccel_shared, q->slots[s].cmd_shmem_id);
            }
        }
    }
    if (ioa && q->ioaccel_cq) {
        ioa->commandQueueRelease(q->ioaccel_cq);
    }
    if (q->dispatch_q) {
        dispatch_sync(q->dispatch_q, ^{});
        dispatch_release(q->dispatch_q);
    }
    for (uint32_t s = 0u; s < NVGL_CQ_SHMEM_SLOTS; ++s) {
        if (q->slots[s].notify_completed) {
            Block_release(q->slots[s].notify_completed);
            q->slots[s].notify_completed = NULL;
        }
    }
    pthread_cond_destroy(&q->wait_cond);
    pthread_mutex_destroy(&q->wait_lock);
    free(q);
}

bool nvgl_queue_wait_seq(NVGLCommandQueue *q, uint64_t seq) {
    if (!q || seq == 0u) {
        return true;
    }
    // Lock-free fast path when GPU already completed this sequence.
    if (__builtin_expect(__atomic_load_n(&q->completed_seq, __ATOMIC_ACQUIRE) >= seq, 1)) {
        return true;
    }
    // Brief time-bounded adaptive spin (~95 us) to catch fast compute/copy completions without thread sleep latency.
    static mach_timebase_info_data_t s_tb = {0u, 0u};
    if (__builtin_expect(s_tb.denom == 0u, 0)) {
        mach_timebase_info(&s_tb);
    }
    const uint64_t spin_budget_ticks =
        (s_tb.numer != 0u) ? ((95000ull * (uint64_t)s_tb.denom) / (uint64_t)s_tb.numer) : 95000ull;
    const uint64_t spin_deadline = mach_absolute_time() + spin_budget_ticks;
    for (uint32_t spin = 0u; spin < 65536u; ++spin) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        __asm__ volatile("yield");
#endif
        if (__atomic_load_n(&q->completed_seq, __ATOMIC_ACQUIRE) >= seq) {
            return true;
        }
        if ((spin & 31u) == 31u && mach_absolute_time() >= spin_deadline) {
            break;
        }
    }
    pthread_mutex_lock(&q->wait_lock);
    if (__atomic_load_n(&q->completed_seq, __ATOMIC_ACQUIRE) >= seq) {
        pthread_mutex_unlock(&q->wait_lock);
        return true;
    }
    struct timeval tv;
    gettimeofday(&tv, NULL);
    struct timespec ts;
    ts.tv_sec = tv.tv_sec + 30;
    ts.tv_nsec = tv.tv_usec * 1000L;

    bool timed_out = false;
    while (__atomic_load_n(&q->completed_seq, __ATOMIC_ACQUIRE) < seq) {
        int wrc = pthread_cond_timedwait(&q->wait_cond, &q->wait_lock, &ts);
        if (wrc == ETIMEDOUT) {
            timed_out = (__atomic_load_n(&q->completed_seq, __ATOMIC_ACQUIRE) < seq);
            break;
        }
    }
    pthread_mutex_unlock(&q->wait_lock);
    if (timed_out) {
        fprintf(stderr, "[nvgl_ioaccel] GPU completion timed out (seq=%llu)\n", (unsigned long long)seq);
        return false;
    }
    return true;
}

bool nvgl_queue_wait_idle(NVGLCommandQueue *q) {
    if (!q) {
        return true;
    }
    uint64_t target = __atomic_load_n(&q->submitted_seq, __ATOMIC_ACQUIRE);
    return nvgl_queue_wait_seq(q, target);
}

uint64_t nvgl_queue_get_submitted_seq(NVGLCommandQueue *q) {
    if (!q) {
        return 0u;
    }
    return __atomic_load_n(&q->submitted_seq, __ATOMIC_ACQUIRE);
}

uint64_t nvgl_queue_get_completed_seq(NVGLCommandQueue *q) {
    if (!q) {
        return UINT64_MAX;
    }
    return __atomic_load_n(&q->completed_seq, __ATOMIC_ACQUIRE);
}

uint64_t nvgl_queue_submit_async(NVGLCommandQueue *q,
                                 const NVMTLGpfifoWireEntry *entries,
                                 uint32_t entry_count,
                                 const NVGLBuffer *const *read_bufs,
                                 uint32_t read_count,
                                 const NVGLBuffer *const *write_bufs,
                                 uint32_t write_count,
                                 uint32_t submit_flags) {
    if (!q || !entries || entry_count == 0u) {
        return 0u;
    }
    const NVGLIOAccelAPI *ioa = load_ioaccel_api();
    if (!ioa) {
        return 0u;
    }

    const uint32_t slot_idx = q->next_slot;
    NVGLCommandQueueSlot *slot = &q->slots[slot_idx];
    q->next_slot = (q->next_slot + 1u) % NVGL_CQ_SHMEM_SLOTS;
    if (slot->pending_seq != 0u) {
        if (!nvgl_queue_wait_seq(q, slot->pending_seq)) {
            return 0u;
        }
        slot->pending_seq = 0u;
    }

    // 1. Write NVKernelCmdGpfifoSubmit packet into command buffer shmem at offset 0.
    const size_t cmd_bytes = nvmtl_encode_gpfifo_kernel_cmd_flags(
        slot->cmd_shmem_ptr, slot->cmd_shmem_size, entries, entry_count, submit_flags);
    if (cmd_bytes == 0u) {
        return 0u;
    }

    // 2. Build IOAccelSegmentListHeader + IOAccelSegmentResourceListHeader + ResourceGroups.
    uint8_t *seg = (uint8_t *)slot->seg_shmem_ptr;
    NVGLIOAccelSegmentListHeader *list_hdr = (NVGLIOAccelSegmentListHeader *)seg;
    NVGLIOAccelSegmentResourceListHeader *res_hdr =
        (NVGLIOAccelSegmentResourceListHeader *)(seg + sizeof(NVGLIOAccelSegmentListHeader));
    NVGLIOAccelResourceGroup *groups =
        (NVGLIOAccelResourceGroup *)(seg + sizeof(NVGLIOAccelSegmentListHeader) +
                                      sizeof(NVGLIOAccelSegmentResourceListHeader));

    // Deduplicated resource list combining read (0x2) / write (0x3) flags (linear fast-path for small submits).
    uint32_t ids[512];
    uint64_t sizes[512];
    uint16_t flags[512];
    uint32_t nres = 0u;

    if (read_count + write_count <= 24u) {
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            const NVGLBuffer *const *arr = (pass == 0u) ? read_bufs : write_bufs;
            const uint32_t cnt = (pass == 0u) ? read_count : write_count;
            const uint16_t flag_bit = (pass == 0u) ? 0x2u : 0x3u;
            for (uint32_t i = 0; i < cnt; ++i) {
                if (!arr || !arr[i] || arr[i]->resource_id == 0u) {
                    continue;
                }
                const uint32_t rid = arr[i]->resource_id;
                bool found = false;
                for (uint32_t j = 0; j < nres; ++j) {
                    if (ids[j] == rid) {
                        flags[j] |= flag_bit;
                        found = true;
                        break;
                    }
                }
                if (!found && nres < 512u) {
                    ids[nres] = rid;
                    sizes[nres] = arr[i]->size;
                    flags[nres] = flag_bit;
                    ++nres;
                }
            }
        }
    } else {
        uint16_t ht[1024];
        memset(ht, 0, sizeof(ht));
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            const NVGLBuffer *const *arr = (pass == 0u) ? read_bufs : write_bufs;
            const uint32_t cnt = (pass == 0u) ? read_count : write_count;
            const uint16_t flag_bit = (pass == 0u) ? 0x2u : 0x3u;
            for (uint32_t i = 0; i < cnt; ++i) {
                if (!arr || !arr[i] || arr[i]->resource_id == 0u) {
                    continue;
                }
                uint32_t rid = arr[i]->resource_id;
                uint32_t h = (rid * 2654435761u) >> 22; // 10-bit hash (0..1023)
                for (uint32_t probe = 0; probe < 1024u; ++probe) {
                    uint32_t idx_h = (h + probe) & 1023u;
                    uint16_t entry_1 = ht[idx_h];
                    if (entry_1 == 0u) {
                        if (nres < 512u) {
                            ids[nres] = rid;
                            sizes[nres] = arr[i]->size;
                            flags[nres] = flag_bit;
                            ++nres;
                            ht[idx_h] = (uint16_t)nres;
                        }
                        break;
                    }
                    if (ids[entry_1 - 1u] == rid) {
                        flags[entry_1 - 1u] |= flag_bit;
                        break;
                    }
                }
            }
        }
    }

    const uint32_t num_groups = (nres + 5u) / 6u;
    for (uint32_t g = 0; g < num_groups; ++g) {
        memset(&groups[g], 0, sizeof(NVGLIOAccelResourceGroup));
        groups[g].next_group = 0xFFFFu;
        uint16_t cnt = 0u;
        for (uint32_t s = 0; s < 6u; ++s) {
            const uint32_t idx = g * 6u + s;
            if (idx >= nres) {
                break;
            }
            groups[g].resource_id[s] = ids[idx];
            groups[g].resource_sizes[s] = sizes[idx];
            groups[g].resource_flags[s] = flags[idx];
            ++cnt;
        }
        groups[g].count = cnt;
    }

    memset(res_hdr, 0, sizeof(*res_hdr));
    res_hdr->kernel_commands_start_offset = 0u;
    res_hdr->kernel_commands_end_offset = (uint32_t)cmd_bytes;
    res_hdr->total_resources = nres;
    res_hdr->resource_group_count = num_groups;

    const uint32_t total_seg_bytes = (uint32_t)(sizeof(NVGLIOAccelSegmentListHeader) +
                                                sizeof(NVGLIOAccelSegmentResourceListHeader) +
                                                num_groups * sizeof(NVGLIOAccelResourceGroup));
    list_hdr->trace_id = 0u;
    list_hdr->segment_count = 1u;
    list_hdr->length = total_seg_bytes | 0x80000000u;

    // 3. Submit via IOAccelCommandQueueSubmitCommandBuffers asynchronously using permanent heap block.
    pthread_mutex_lock(&q->wait_lock);
    const uint64_t target_seq = q->submitted_seq + 1u;
    __atomic_store_n(&q->submitted_seq, target_seq, __ATOMIC_RELEASE);
    slot->pending_seq = target_seq;
    q->inflight_mask |= (1ull << slot_idx);
    pthread_mutex_unlock(&q->wait_lock);

    static void (^const empty_scheduled_block)(void) = ^{};
    void (^completed_block)(void) = Block_copy(slot->notify_completed);
    NVGLIOAccelSubmitArgs submit;
    memset(&submit, 0, sizeof(submit));
    submit.version = 0u;
    submit.count = 1u;
    submit.cmds[0].cmd_buf_shmem_id = slot->cmd_shmem_id;
    submit.cmds[0].seg_list_shmem_id = slot->seg_shmem_id;
    submit.cmds[0].notify_scheduled = empty_scheduled_block;
    submit.cmds[0].notify_completed = completed_block;

    // Drain CPU store/WC buffers before exposing sysmem pushbuf/QMD/cbuf/staging writes to GPU DMA/compute.
    if (submit_flags & NVMTL_SUBMIT_FLAG_SYSMEM_READ) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_sfence();
#endif
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }

    IOReturn rc = ioa->commandQueueSubmitCommandBuffers(q->ioaccel_cq, &submit);
    if (rc != kIOReturnSuccess) {
        Block_release(completed_block);
        fprintf(stderr, "[nvgl_ioaccel] IOAccelCommandQueueSubmitCommandBuffers failed: 0x%x\n", rc);
        pthread_mutex_lock(&q->wait_lock);
        slot->pending_seq = 0u;
        q->inflight_mask &= ~(1ull << slot_idx);
        uint64_t new_done = q->submitted_seq;
        uint64_t mask = q->inflight_mask;
        while (mask != 0ull) {
            const unsigned idx = (unsigned)__builtin_ctzll(mask);
            mask &= mask - 1ull;
            const uint64_t pseq = q->slots[idx].pending_seq;
            if (pseq > 0ull && pseq - 1ull < new_done) {
                new_done = pseq - 1ull;
            }
        }
        if (new_done > q->completed_seq) {
            __atomic_store_n(&q->completed_seq, new_done, __ATOMIC_RELEASE);
        }
        pthread_cond_broadcast(&q->wait_cond);
        pthread_mutex_unlock(&q->wait_lock);
        return 0u;
    }

    return target_seq;
}

bool nvgl_queue_submit_and_wait(NVGLCommandQueue *q,
                                const NVMTLGpfifoWireEntry *entries,
                                uint32_t entry_count,
                                const NVGLBuffer *const *read_bufs,
                                uint32_t read_count,
                                const NVGLBuffer *const *write_bufs,
                                uint32_t write_count,
                                uint32_t submit_flags) {
    uint64_t seq = nvgl_queue_submit_async(
        q, entries, entry_count, read_bufs, read_count, write_bufs, write_count, submit_flags);
    if (seq == 0u) {
        return false;
    }
    return nvgl_queue_wait_seq(q, seq);
}
