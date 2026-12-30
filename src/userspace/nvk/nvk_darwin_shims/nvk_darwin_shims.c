//
// nvk_darwin_shims.c
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

// SPDX-License-Identifier: MIT

#include "nvkmd_darwin/nvkmd_darwin.h"
#include "nvk_device.h"
#include "nvk_physical_device.h"
#include "nvk_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "vk_queue.h"
#include "wsi/nvk_darwin_wsi.h"
#include "vk_semaphore.h"
#include "vk_fence.h"
#include "nvk_rust.h"
#include "vk_drm_syncobj.h"
#include "wsi_common.h"
#include "xf86drm.h"

#include "util/build_id.h"

#include <stdlib.h>
#include <uuid/uuid.h>

int drmGetDevices2(uint32_t flags, drmDevicePtr devices[], int max_devices) {
    (void)flags;
    if (!devices || max_devices <= 0)
        return 0;

    const uint32_t count = nvkmd_darwin_enumerate_gpu_count();
    const int n = (int)(count < (uint32_t)max_devices ? count : (uint32_t)max_devices);
    for (int i = 0; i < n; i++) {
        drmDevicePtr d = (drmDevicePtr)calloc(1, sizeof(*d));
        if (!d)
            return i;
        d->darwin_gpu_index = (uint32_t)i;
        devices[i] = d;
    }
    return n;
}

void drmFreeDevices(drmDevicePtr devices[], int count) {
    if (!devices)
        return;
    for (int i = 0; i < count; i++) {
        free(devices[i]);
        devices[i] = NULL;
    }
}

VkResult nvkmd_nouveau_try_create_pdev(struct _drmDevice *drm_device,
                                       struct vk_object_base *log_obj,
                                       enum nvk_debug debug_flags,
                                       struct nvkmd_pdev **pdev_out) {
    const uint32_t gpu_index = drm_device ? drm_device->darwin_gpu_index : 0U;
    return nvkmd_darwin_try_create_pdev(gpu_index, log_obj, debug_flags, pdev_out);
}

struct nvkmd_darwin_dev *nvkmd_darwin_sync_resolve_dev(struct vk_device *vk_dev) {
    if (!vk_dev)
        return NULL;
    struct nvk_device *dev = container_of(vk_dev, struct nvk_device, vk);
    return dev->nvkmd ? nvkmd_darwin_dev(dev->nvkmd) : NULL;
}

void vk_drm_syncobj_finish(struct vk_device *device, struct vk_sync *sync) {
    (void)device;
    (void)sync;
}

struct util_sync_provider;
struct util_sync_provider *util_sync_provider_drm(int drm_fd) {
    (void)drm_fd;
    return NULL;
}

VkResult vk_drm_syncobj_copy_payloads(struct vk_device *device,
                                      uint32_t wait_count,
                                      const struct vk_sync_wait *waits,
                                      uint32_t signal_count,
                                      const struct vk_sync_signal *signals) {
    (void)device;
    if (wait_count > 0 && waits != NULL) {
        struct nvkmd_darwin_sync *first = nvkmd_darwin_sync(waits[0].sync);
        VkResult vr = nvkmd_darwin_sync_cpu_wait(first->dev, wait_count, waits, VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
        if (vr != VK_SUCCESS)
            return vr;
    }
    for (uint32_t i = 0; i < signal_count; i++) {
        struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(signals[i].sync);
        VkResult vr = nvkmd_darwin_sync_cpu_signal(s, signals[i].signal_value);
        if (vr != VK_SUCCESS)
            return vr;
    }
    return VK_SUCCESS;
}

// Mesa zero-pads the Mach-O UUID in copy_build_id_to_sha1. NVK checks the size before copying.
unsigned nvk_darwin_padded_id_size(const struct build_id_note *note) {
    return build_id_length(note) == sizeof(uuid_t) ? BUILD_ID_EXPECTED_HASH_LENGTH : 0;
}

void nvk_video_create_video_session(struct nvk_video_session *vid) {
    if (vid)
        vid->rust = NULL;
}

void nvk_video_destroy_video_session(struct nvk_video_session *vid) {
    if (vid)
        vid->rust = NULL;
}

VkResult nvk_push_video_decode_state_init(struct nvk_queue *queue, struct nv_push *p) {
    (void)queue;
    (void)p;
    return VK_SUCCESS;
}

void nvk_cmd_buffer_begin_video_decode(struct nvk_cmd_buffer *cmd, const VkCommandBufferBeginInfo *begin_info) {
    (void)cmd;
    (void)begin_info;
}

void nvk_video_cmd_begin_video_coding_khr(struct nvk_cmd_buffer *cmd, const VkVideoBeginCodingInfoKHR *begin_info) {
    (void)cmd;
    (void)begin_info;
}

VkResult nvk_video_cmd_decode_video_khr(struct nvk_cmd_buffer *cmd, const VkVideoDecodeInfoKHR *frame_info) {
    (void)cmd;
    (void)frame_info;
    return VK_ERROR_FEATURE_NOT_PRESENT;
}

VkResult wsi_common_create_swapchain_image(const struct wsi_device *wsi,
                                           const VkImageCreateInfo *pCreateInfo,
                                           VkImage *pImage) {
    (void)wsi;
    (void)pCreateInfo;
    (void)pImage;
    return VK_ERROR_FEATURE_NOT_PRESENT;
}

VkDeviceMemory wsi_common_get_memory(VkSwapchainKHR _swapchain, uint32_t index) {
    (void)_swapchain;
    (void)index;
    return VK_NULL_HANDLE;
}

// NVK selects its WSI platforms at build time. Keep its platform-independent extensions.
static const struct vk_instance_extension_table *darwin_extensions(const struct vk_instance_extension_table *base) {
    static dispatch_once_t once;
    static struct vk_instance_extension_table extensions;
    dispatch_once(&once, ^{
        extensions = *base;
        extensions.EXT_headless_surface = false;
        extensions.KHR_surface = true;
        extensions.KHR_get_surface_capabilities2 = true;
        extensions.EXT_swapchain_colorspace = true;
        extensions.EXT_metal_surface = true;
        extensions.MVK_macos_surface = true;
    });
    return &extensions;
}

VkResult nvk_darwin_enumerate_extensions(const struct vk_instance_extension_table *base,
                                         uint32_t *count,
                                         VkExtensionProperties *properties) {
    return vk_enumerate_instance_extension_properties(darwin_extensions(base), count, properties);
}

VkResult nvk_darwin_instance_init(struct vk_instance *instance,
                                  const struct vk_instance_extension_table *base,
                                  const struct vk_instance_dispatch_table *dispatch,
                                  const VkInstanceCreateInfo *info,
                                  const VkAllocationCallbacks *alloc) {
    return vk_instance_init(instance, darwin_extensions(base), dispatch, info, alloc);
}

VkResult nvk_darwin_create_physical_device(struct vk_instance *instance,
                                           struct _drmDevice *drm,
                                           struct vk_physical_device **out) {
    VkResult result = nvk_create_drm_physical_device(instance, drm, out);
    if (result != VK_SUCCESS)
        return result;
    struct vk_device_extension_table *ext = &(*out)->supported_extensions;
    ext->KHR_swapchain = true;
    // The Darwin WSI and NVK dispatch tables lack required commands for these extensions.
    ext->EXT_hdr_metadata = false;
    ext->NVX_image_view_handle = false;
    ext->NVX_binary_import = false;
    ext->KHR_external_fence_fd = false;
    ext->KHR_external_memory_fd = false;
    ext->KHR_external_semaphore_fd = false;
    ext->EXT_external_memory_dma_buf = false;
    ext->EXT_image_drm_format_modifier = false;
    ext->EXT_physical_device_drm = false;
    ext->EXT_queue_family_foreign = false;

    // NVK creates a host-visible VRAM type even when the BAR size is unknown.
    struct nvk_physical_device *pdev = container_of(*out, struct nvk_physical_device, vk);
    if (!pdev->info.bar_size_B) {
        const VkMemoryPropertyFlags bar = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        uint32_t count = 0;
        for (uint32_t i = 0; i < pdev->mem_type_count; ++i) {
            if ((pdev->mem_types[i].propertyFlags & bar) != bar)
                pdev->mem_types[count++] = pdev->mem_types[i];
        }
        pdev->mem_type_count = count;
    }
    return VK_SUCCESS;
}

VkResult nvk_EnumerateInstanceLayerProperties(uint32_t *count, VkLayerProperties *properties) {
    *count = 0;
    return VK_SUCCESS;
}

// Zink loads these two symbols directly from libvulkan.1.dylib.
PUBLIC PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance instance, const char *name) {
    return nvk_GetInstanceProcAddr(instance, name);
}

PUBLIC PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice device, const char *name) {
    return vk_common_GetDeviceProcAddr(device, name);
}

VkBool32 nvk_darwin_swapchain_colorspace(VkInstance handle) {
    VK_FROM_HANDLE(vk_instance, instance, handle);
    return instance->enabled_extensions.EXT_swapchain_colorspace;
}

const struct vk_device_dispatch_table *nvk_darwin_dispatch(VkDevice handle) {
    VK_FROM_HANDLE(vk_device, device, handle);
    return &device->dispatch_table;
}

VkDevice nvk_darwin_queue_device(VkQueue handle, uint32_t *family) {
    VK_FROM_HANDLE(vk_queue, queue, handle);
    *family = queue->queue_family_index;
    return vk_device_to_handle(queue->base.device);
}

VkResult nvk_darwin_present_lost(VkDevice handle) {
    VK_FROM_HANDLE(nvk_device, device, handle);
    nvkmd_darwin_dev_mark_lost(nvkmd_darwin_dev(device->nvkmd));
    return vk_device_set_lost(&device->vk, "Present failed after queue submission");
}

uint64_t nvk_darwin_registry_id(VkDevice handle) {
    VK_FROM_HANDLE(nvk_device, device, handle);
    return nvkmd_darwin_pdev(nvk_device_physical(device)->nvkmd)->registry_id;
}

uint32_t nvk_darwin_memory_type(VkDevice handle,
                                uint32_t bits,
                                VkMemoryPropertyFlags required,
                                VkMemoryPropertyFlags preferred) {
    VK_FROM_HANDLE(nvk_device, device, handle);
    const struct nvk_physical_device *pdev = nvk_device_physical(device);
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < pdev->mem_type_count; ++i) {
        const VkMemoryPropertyFlags flags = pdev->mem_types[i].propertyFlags;
        if (!(bits & (1U << i)) || (flags & required) != required)
            continue;
        if ((flags & preferred) == preferred)
            return i;
        if (fallback == UINT32_MAX)
            fallback = i;
    }
    return fallback;
}

VkResult nvk_darwin_surface_support(VkPhysicalDevice handle,
                                    uint32_t family,
                                    VkSurfaceKHR surface,
                                    VkBool32 *supported) {
    VK_FROM_HANDLE(nvk_physical_device, pdev, handle);
    if (!pdev || !surface || !supported)
        return VK_ERROR_SURFACE_LOST_KHR;
    *supported =
        family < pdev->queue_family_count && (pdev->queue_families[family].queue_flags & VK_QUEUE_GRAPHICS_BIT);
    return VK_SUCCESS;
}

// Mesa's single-type wait path assumes every payload, including acquire, uses the native type.
VkResult nvk_darwin_acquire(VkDevice handle, VkSemaphore sem_handle, VkFence fence_handle) {
    VK_FROM_HANDLE(vk_device, device, handle);
    VK_FROM_HANDLE(vk_semaphore, sem, sem_handle);
    VK_FROM_HANDLE(vk_fence, fence, fence_handle);
    struct vk_sync *sem_sync = NULL, *fence_sync = NULL;
    if (sem) {
        VkResult result = vk_sync_create(device, sem->permanent.type, 0, 1, &sem_sync);
        if (result != VK_SUCCESS)
            return result;
    }
    if (fence) {
        VkResult result = vk_sync_create(device, fence->permanent.type, 0, 1, &fence_sync);
        if (result != VK_SUCCESS) {
            if (sem_sync)
                vk_sync_destroy(device, sem_sync);
            return result;
        }
        vk_fence_reset_temporary(device, fence);
        fence->temporary = fence_sync;
    }
    if (sem) {
        vk_semaphore_reset_temporary(device, sem);
        sem->temporary = sem_sync;
    }
    return VK_SUCCESS;
}
