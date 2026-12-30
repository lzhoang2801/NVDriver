//
// nvk_darwin_wsi.h
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#pragma once

#include "vk_dispatch_table.h"
#include "util/simple_mtx.h"

#ifdef __cplusplus
extern "C" {
#endif

VkResult nvk_wsi_present_zink(VkQueue queue,
                              simple_mtx_t *queueLock,
                              void *metalLayer,
                              VkImage image,
                              VkImageLayout layout,
                              uint32_t width,
                              uint32_t height,
                              int interval);
VkBool32 nvk_darwin_swapchain_colorspace(VkInstance instance);
const struct vk_device_dispatch_table *nvk_darwin_dispatch(VkDevice device);
VkDevice nvk_darwin_queue_device(VkQueue queue, uint32_t *family);
VkResult nvk_darwin_present_lost(VkDevice device);
uint64_t nvk_darwin_registry_id(VkDevice device);
uint32_t nvk_darwin_memory_type(VkDevice device,
                                uint32_t bits,
                                VkMemoryPropertyFlags required,
                                VkMemoryPropertyFlags preferred);
VkResult nvk_darwin_acquire(VkDevice device, VkSemaphore semaphore, VkFence fence);
VkResult nvk_darwin_import_userptr(VkDevice device, const VkMemoryAllocateInfo *info, void *ptr, VkDeviceMemory *out);
VkResult nvk_darwin_surface_support(VkPhysicalDevice physical,
                                    uint32_t family,
                                    VkSurfaceKHR surface,
                                    VkBool32 *supported);

#ifdef __cplusplus
}
#endif
