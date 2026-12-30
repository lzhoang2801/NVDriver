//
// nvkmd_darwin_mem.c
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvkmd_darwin.h"
#include "wsi/nvk_darwin_wsi.h"

#include "nvidia/hwref/turing/tu102/dev_mmu.h"
#include "util/u_math.h"

#include "nvk_device.h"
#include "nvk_physical_device.h"
#include "nvk_device_memory.h"
#include "util/u_atomic.h"
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static uint32_t compressed_nv_flags_for_pte_kind(uint8_t pte_kind) {
    switch (pte_kind) {
    case NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE:
    case NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC:
        return kNVResFlagCompressed;
    case NV_MMU_PTE_KIND_S8_COMPRESSIBLE_DISABLE_PLC:
        return kNVResFlagCompressed | kNVResFlagStencilS8;
    case NV_MMU_PTE_KIND_Z16_COMPRESSIBLE_DISABLE_PLC:
        return kNVResFlagCompressed | kNVResFlagDepthZ16;
    case NV_MMU_PTE_KIND_S8Z24_COMPRESSIBLE_DISABLE_PLC:
    case NV_MMU_PTE_KIND_Z24S8_COMPRESSIBLE_DISABLE_PLC:
        return kNVResFlagCompressed | kNVResFlagDepthZ24S8;
    case NV_MMU_PTE_KIND_ZF32_X24S8_COMPRESSIBLE_DISABLE_PLC:
        return kNVResFlagCompressed | kNVResFlagDepthZ32FS8;
    default:
        return 0U;
    }
}

static VkResult alloc_mem(struct nvkmd_dev *_dev,
                          struct vk_object_base *log_obj,
                          uint64_t size_B,
                          uint64_t align_B,
                          uint8_t pte_kind,
                          enum nvkmd_mem_flags flags,
                          void *host_ptr,
                          struct nvkmd_mem **mem_out) {
    struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_dev);
    const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

    if (nvkmd_darwin_dev_is_lost(dev))
        return VK_ERROR_DEVICE_LOST;

    if (util_bitcount(flags & NVKMD_MEM_PLACEMENT_FLAGS) != 1 || !util_is_power_of_two_or_zero64(align_B))
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;

    const bool force_gart = (_dev->pdev->debug_flags & NVK_DEBUG_FORCE_GART) != 0;
    const bool want_map = (flags & NVKMD_MEM_CAN_MAP) != 0;
    const bool want_gart = force_gart || ((flags & NVKMD_MEM_GART) != 0);
    const bool want_vram_only = !force_gart && ((flags & NVKMD_MEM_VRAM) != 0);

    const uint64_t min_align_B = _dev->pdev->bind_align_B;
    uint64_t eff_align_B = MAX2(align_B, min_align_B);
    if (!want_gart && size_B >= NV_KABI_PAGE_BIG_BYTES)
        eff_align_B = MAX2(eff_align_B, NV_KABI_PAGE_BIG_BYTES);
    if (!want_gart && !want_map && (size_B % NV_KABI_PAGE_HUGE_BYTES) == 0)
        eff_align_B = MAX2(eff_align_B, NV_KABI_PAGE_HUGE_BYTES);
    if (!size_B || !util_is_power_of_two_nonzero64(eff_align_B) || size_B > UINT64_MAX - (eff_align_B - 1))
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    const uint64_t alloc_size_B = align64(size_B, eff_align_B);

    /* Discrete GPU mappings (WB sysmem & WC BAR1) are coherent with host/GPU via NVChannel barriers. */
    flags |= NVKMD_MEM_COHERENT;

    IOAccelResourceRef res = NULL;
    void *native_cpu = NULL;
    // NVRMOpen accounts for BAR1 across all clients and can refuse a mapping under pressure.
    if (!want_gart && (!want_map || alloc_size_B <= _dev->pdev->dev_info.bar_size_B)) {
        NVAccelNewResourceArgs args = {0};
        args.base.data.type = NV_IOACCEL_RES_TYPE_VIDMEM;
        args.base.data.cache_mode = want_map ? NV_IOACCEL_CACHE_MODE_WC : NV_IOACCEL_CACHE_MODE_WB;
        args.base.data.version_tag = 1;
        args.base.data.flags = want_map ? 0 : NV_IOACCEL_RES_FLAGS_PRIVATE;
        args.base.data.alignment = eff_align_B;
        args.base.data.virtual_size = alloc_size_B;
        args.base.data.resident_size = alloc_size_B;
        args.nvMagic = kNVResArgsMagic;
        args.nvFlags = kNVResFlagPinResident;
        if (want_map) {
            args.nvFlags |= kNVResFlagBar1CpuVisible;
        } else if (pte_kind) {
            args.nvFlags |= kNVResFlagBlockLinear;
            if (_dev->pdev->kmd_info.has_compression && alloc_size_B >= NV_KABI_PAGE_BIG_BYTES)
                args.nvFlags |= compressed_nv_flags_for_pte_kind(pte_kind);
        }
        res = ioa->resource_create(dev->accel_shared, &args, sizeof(args));
        if (res && want_map) {
            NVResourceInfoReturn info = {0};
            if (ioa->resource_get_info(res, &info, sizeof(info)) &&
                info.magic == kNVResInfoMagic &&
                (info.flags & kNVResInfoFlagBar1Mapped) &&
                info.bar1UserVa) {
                native_cpu = (void *)(uintptr_t)info.bar1UserVa;
            } else {
                ioa->resource_release(res);
                res = NULL;
            }
        }
    }

    const bool is_vram = res != NULL;
    if (!res && !want_vram_only) {
        NVAccelNewResourceArgs args = {0};
        args.base.data.type = host_ptr ? NV_IOACCEL_RES_TYPE_USERPTR : NV_IOACCEL_RES_TYPE_SYSMEM;
        args.base.data.user_ptr[0] = args.base.data.user_ptr[1] = (uintptr_t)host_ptr;
        args.base.data.cache_mode = NV_IOACCEL_CACHE_MODE_WB;
        args.base.data.plane_width = 1;
        args.base.data.plane_height = 1;
        args.base.data.plane_pitch = 1;
        args.base.data.sysmem_size = alloc_size_B;
        args.base.data.version_tag = 1;
        args.base.data.num_levels = 1;
        args.base.data.bpp = 1;
        args.base.data.flags = NV_IOACCEL_RES_FLAGS_DEFAULT;
        args.base.data.resident_size = alloc_size_B;
        args.nvMagic = kNVResArgsMagic;
        args.nvFlags = kNVResFlagPinResident;

        res = ioa->resource_create(dev->accel_shared, &args, sizeof(args));
        if (res)
            native_cpu = host_ptr ? host_ptr : ioa->resource_get_data_bytes(res);
    }

    if (!res)
        return host_ptr ? VK_ERROR_INVALID_EXTERNAL_HANDLE : VK_ERROR_OUT_OF_DEVICE_MEMORY;

    const uint32_t res_id = nvkmd_darwin_resource_get_id(res);
    if (res_id == 0) {
        ioa->resource_release(res);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }

    struct nvkmd_darwin_mem *mem = calloc(1, sizeof(*mem));
    if (!mem) {
        ioa->resource_release(res);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    nvkmd_mem_init(&dev->base, &mem->base, &nvkmd_darwin_mem_ops, flags, alloc_size_B, (uint32_t)min_align_B);
    mem->resource = res;
    mem->resource_id = res_id;
    mem->native_cpu_ptr = native_cpu;
    mem->is_vram = is_vram;
    mem->is_bar1_wc = is_vram && want_map;

    enum nvkmd_va_flags va_flags = is_vram ? 0 : NVKMD_VA_GART;
    VkResult vr =
        nvkmd_dev_alloc_va(&dev->base, log_obj, va_flags, pte_kind, alloc_size_B, eff_align_B, 0, &mem->base.va);
    if (vr != VK_SUCCESS)
        goto fail_mem;

    vr = nvkmd_va_bind_mem(mem->base.va, log_obj, 0, &mem->base, 0, alloc_size_B);
    if (vr != VK_SUCCESS)
        goto fail_va;

    *mem_out = &mem->base;
    return VK_SUCCESS;

fail_va:
    if (mem->base.va)
        nvkmd_va_free(mem->base.va);
fail_mem:
    ioa->resource_release(mem->resource);
    simple_mtx_destroy(&mem->base.map_mutex);
    free(mem);
    return vr;
}

VkResult nvkmd_darwin_alloc_mem(struct nvkmd_dev *dev,
                                struct vk_object_base *log_obj,
                                uint64_t size_B,
                                uint64_t align_B,
                                enum nvkmd_mem_flags flags,
                                struct nvkmd_mem **mem_out) {
    return alloc_mem(dev, log_obj, size_B, align_B, 0, flags, NULL, mem_out);
}

VkResult nvkmd_darwin_alloc_tiled_mem(struct nvkmd_dev *_dev,
                                      struct vk_object_base *log_obj,
                                      uint64_t size_B,
                                      uint64_t align_B,
                                      uint8_t pte_kind,
                                      uint16_t tile_mode,
                                      enum nvkmd_mem_flags flags,
                                      struct nvkmd_mem **mem_out) {
    return alloc_mem(_dev, log_obj, size_B, align_B, pte_kind, flags, NULL, mem_out);
}

VkResult nvkmd_darwin_import_dma_buf(
    struct nvkmd_dev *_dev, struct vk_object_base *log_obj, int fd, uint64_t va_align_B, struct nvkmd_mem **mem_out) {
    return VK_ERROR_INVALID_EXTERNAL_HANDLE;
}

static void nvkmd_darwin_mem_free(struct nvkmd_mem *_mem) {
    struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
    const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

    if (mem->base.va) {
        nvkmd_va_free(mem->base.va);
        mem->base.va = NULL;
    }
    if (mem->resource) {
        ioa->resource_release(mem->resource);
        mem->resource = NULL;
    }
    simple_mtx_destroy(&mem->base.map_mutex);
    free(mem);
}

static VkResult nvkmd_darwin_mem_map(struct nvkmd_mem *_mem,
                                     struct vk_object_base *log_obj,
                                     enum nvkmd_mem_map_flags map_flags,
                                     void *fixed_addr,
                                     void **map_out) {
    (void)log_obj;
    struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
    if (!mem->native_cpu_ptr)
        return VK_ERROR_MEMORY_MAP_FAILED;

    if (!(map_flags & NVKMD_MEM_MAP_CLIENT)) {
        *map_out = mem->native_cpu_ptr;
        return VK_SUCCESS;
    }

    // Client overmap must not invalidate the driver's own CPU mapping.
    const bool fixed = map_flags & NVKMD_MEM_MAP_FIXED;
    mach_vm_address_t target = fixed ? (uintptr_t)fixed_addr : 0;
    vm_prot_t current, maximum;
    kern_return_t kr = mach_vm_remap(mach_task_self(),
                                     &target,
                                     mem->base.size_B,
                                     0,
                                     fixed ? VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE : VM_FLAGS_ANYWHERE,
                                     mach_task_self(),
                                     (uintptr_t)mem->native_cpu_ptr,
                                     FALSE,
                                     &current,
                                     &maximum,
                                     VM_INHERIT_NONE);
    if (kr != KERN_SUCCESS || (fixed && target != (uintptr_t)fixed_addr))
        return VK_ERROR_MEMORY_MAP_FAILED;
    *map_out = (void *)(uintptr_t)target;
    return VK_SUCCESS;
}

static void nvkmd_darwin_mem_unmap(struct nvkmd_mem *_mem, enum nvkmd_mem_map_flags map_flags, void *map) {
    struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
    if (mem->is_bar1_wc) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_sfence();
#else
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    }
    if (map && map != mem->native_cpu_ptr) {
        (void)mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)(uintptr_t)map, mem->base.size_B);
    }
}

static VkResult nvkmd_darwin_mem_overmap(struct nvkmd_mem *_mem,
                                         struct vk_object_base *log_obj,
                                         enum nvkmd_mem_map_flags map_flags,
                                         void *map) {
    (void)log_obj;
    (void)map_flags;
    struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
    if (!map || map == mem->native_cpu_ptr)
        return VK_ERROR_MEMORY_MAP_FAILED;

    void *res = mmap(map, mem->base.size_B, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (res == MAP_FAILED)
        return VK_ERROR_MEMORY_MAP_FAILED;
    if (res != map)
        return VK_ERROR_MEMORY_MAP_FAILED;
    return VK_SUCCESS;
}

static void nvkmd_darwin_mem_sync_to_gpu(struct nvkmd_mem *_mem, uint64_t offset_B, uint64_t range_B) {
    struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
    (void)offset_B;
    (void)range_B;
    if (mem->is_bar1_wc) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_sfence();
#else
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    } else {
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
}

static void nvkmd_darwin_mem_sync_from_gpu(struct nvkmd_mem *_mem, uint64_t offset_B, uint64_t range_B) {
    (void)_mem;
    (void)offset_B;
    (void)range_B;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
}

static VkResult nvkmd_darwin_mem_export_dma_buf(struct nvkmd_mem *_mem, struct vk_object_base *log_obj, int *fd_out) {
    (void)_mem;
    (void)log_obj;
    (void)fd_out;
    return VK_ERROR_TOO_MANY_OBJECTS;
}

static uint32_t nvkmd_darwin_mem_log_handle(struct nvkmd_mem *_mem) { return nvkmd_darwin_mem(_mem)->resource_id; }

const struct nvkmd_mem_ops nvkmd_darwin_mem_ops = {
    .free = nvkmd_darwin_mem_free,
    .map = nvkmd_darwin_mem_map,
    .unmap = nvkmd_darwin_mem_unmap,
    .overmap = nvkmd_darwin_mem_overmap,
    .sync_to_gpu = nvkmd_darwin_mem_sync_to_gpu,
    .sync_from_gpu = nvkmd_darwin_mem_sync_from_gpu,
    .export_dma_buf = nvkmd_darwin_mem_export_dma_buf,
    .log_handle = nvkmd_darwin_mem_log_handle,
};

// Match NVK's allocation accounting so vkFreeMemory owns the imported mapping.
VkResult nvk_darwin_import_userptr(VkDevice device, const VkMemoryAllocateInfo *info, void *ptr, VkDeviceMemory *out) {
    VK_FROM_HANDLE(nvk_device, dev, device);
    struct nvk_physical_device *pdev = nvk_device_physical_mut(dev);
    const uint32_t align_B = pdev->nvkmd->bind_align_B;
    if (!ptr ||
        ((uintptr_t)ptr % align_B) ||
        !info->allocationSize ||
        info->allocationSize % align_B ||
        info->memoryTypeIndex >= pdev->mem_type_count)
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    struct nvk_device_memory *mem = vk_device_memory_create(&dev->vk, info, NULL, sizeof(*mem));
    if (!mem)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult result = alloc_mem(dev->nvkmd,
                                &dev->vk.base,
                                info->allocationSize,
                                align_B,
                                0,
                                NVKMD_MEM_GART | NVKMD_MEM_SHARED | NVKMD_MEM_CAN_MAP,
                                ptr,
                                &mem->mem);
    if (result != VK_SUCCESS) {
        vk_device_memory_destroy(&dev->vk, NULL, &mem->vk);
        return result;
    }
    // nvkmd_mem_unref removes every allocation from this list, including native imports.
    simple_mtx_lock(&dev->nvkmd->mems_mutex);
    list_addtail(&mem->mem->link, &dev->nvkmd->mems);
    simple_mtx_unlock(&dev->nvkmd->mems_mutex);
    uint32_t heap = pdev->mem_types[info->memoryTypeIndex].heapIndex;
    p_atomic_add(&pdev->mem_heaps[heap].used, mem->mem->size_B);
    *out = nvk_device_memory_to_handle(mem);
    return VK_SUCCESS;
}
