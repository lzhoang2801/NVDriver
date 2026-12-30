//
// nvk_darwin_wsi.mm
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#define VK_USE_PLATFORM_METAL_EXT 1
#define VK_USE_PLATFORM_MACOS_MVK 1
#define VK_NO_PROTOTYPES 1

#import <Cocoa/Cocoa.h>
#import <CoreFoundation/CoreFoundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include "nvk_darwin_wsi.h"
#include "util/stack_array.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

static constexpr uint32_t kMaxSwapImages = 8U;

static id<MTLDevice> findMetalDevice(uint64_t registryID) {
    for (id<MTLDevice> device in MTLCopyAllDevices()) {
        if (device.registryID == registryID)
            return device;
    }
    return nil;
}

struct SurfaceFormat {
    VkSurfaceFormatKHR vk;
    MTLPixelFormat metal;
    uint32_t bpp;
};

static constexpr SurfaceFormat kFormats[] {
    {{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, MTLPixelFormatBGRA8Unorm, 4},
    {{VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, MTLPixelFormatBGRA8Unorm_sRGB, 4},
    {{VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT}, MTLPixelFormatRGBA16Float, 8},
};

struct SurfaceState {
    CAMetalLayer *layer = nil;
    bool ownsMetalLayer = false;
    const bool extended;

    explicit SurfaceState(VkInstance instance) : extended(nvk_darwin_swapchain_colorspace(instance)) {}

    bool supports(const SurfaceFormat &format) const {
        return extended || format.vk.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    }
};

struct SwapSlot {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    bool acquired = false;
};

struct SwapchainState {
    VkDevice device;
    SurfaceState *surface;
    VkExtent2D extent;
    const SurfaceFormat *format;
    std::vector<SwapSlot> slots;
    std::mutex lock;
    std::condition_variable available;
    uint32_t next = 0;
    bool retired = false;
    VkResult presentError = VK_SUCCESS;

    ~SwapchainState() {
        const auto *vk = nvk_darwin_dispatch(device);
        for (auto &slot : slots) {
            if (slot.image)
                vk->DestroyImage(device, slot.image, nullptr);
            if (slot.memory)
                vk->FreeMemory(device, slot.memory, nullptr);
        }
    }
};

template <typename T> static VkResult enumerate(const T *entries, uint32_t total, uint32_t *count, T *out) {
    if (!out) {
        *count = total;
        return VK_SUCCESS;
    }
    *count = std::min(*count, total);
    std::copy_n(entries, *count, out);
    return *count < total ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_CreateMetalSurfaceEXT(VkInstance instance,
                                                                   const VkMetalSurfaceCreateInfoEXT *info,
                                                                   const VkAllocationCallbacks *,
                                                                   VkSurfaceKHR *out) {
    if (!info || !out)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (![info->pLayer isKindOfClass:[CAMetalLayer class]])
        return VK_ERROR_SURFACE_LOST_KHR;
    auto *surface = new SurfaceState(instance);
    surface->layer = info->pLayer;
    *out = reinterpret_cast<VkSurfaceKHR>(surface);
    return VK_SUCCESS;
}

static void onMainThread(dispatch_block_t action) {
    if ([NSThread isMainThread])
        action();
    else
        dispatch_sync(dispatch_get_main_queue(), action);
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_CreateMacOSSurfaceMVK(VkInstance instance,
                                                                   const VkMacOSSurfaceCreateInfoMVK *info,
                                                                   const VkAllocationCallbacks *,
                                                                   VkSurfaceKHR *out) {
    if (!info || !out)
        return VK_ERROR_INITIALIZATION_FAILED;
    NSView *view = (__bridge NSView *)info->pView;
    if (![view isKindOfClass:[NSView class]])
        return VK_ERROR_SURFACE_LOST_KHR;
    auto *surface = new SurfaceState(instance);
    onMainThread(^{
        view.wantsLayer = YES;
        if ([view.layer isKindOfClass:[CAMetalLayer class]]) {
            surface->layer = static_cast<CAMetalLayer *>(view.layer);
            return;
        }
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.frame = view.bounds;
        layer.contentsScale = view.window ? view.window.backingScaleFactor : view.layer.contentsScale;
        layer.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
        [view.layer addSublayer:layer];
        surface->layer = layer;
        surface->ownsMetalLayer = true;
    });
    *out = reinterpret_cast<VkSurfaceKHR>(surface);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL darwin_DestroySurfaceKHR(VkInstance,
                                                           VkSurfaceKHR handle,
                                                           const VkAllocationCallbacks *) {
    auto *surface = reinterpret_cast<SurfaceState *>(handle);
    if (surface && surface->ownsMetalLayer) {
        CAMetalLayer *layer = surface->layer;
        dispatch_async(dispatch_get_main_queue(), ^{
            [layer removeFromSuperlayer];
        });
    }
    delete surface;
}

static VkExtent2D querySurfaceExtent(SurfaceState *surf) {
    VkExtent2D ext {};
    if (surf == nullptr || surf->layer == nil) {
        return ext;
    }
    @autoreleasepool {
        CAMetalLayer *layer = surf->layer;
        CGFloat scale = layer.contentsScale;
        if (scale <= 0.0) {
            scale = 1.0;
        }
        CGSize b = layer.bounds.size;
        if (b.width > 0.0 && b.height > 0.0) {
            ext.width = std::max<uint32_t>(1U, static_cast<uint32_t>(b.width * scale + 0.5));
            ext.height = std::max<uint32_t>(1U, static_cast<uint32_t>(b.height * scale + 0.5));
        } else if (layer.drawableSize.width > 0.0 && layer.drawableSize.height > 0.0) {
            ext.width = std::max<uint32_t>(1U, static_cast<uint32_t>(layer.drawableSize.width + 0.5));
            ext.height = std::max<uint32_t>(1U, static_cast<uint32_t>(layer.drawableSize.height + 0.5));
        }
    }
    return ext;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice,
                                                                                     VkSurfaceKHR surface,
                                                                                     VkSurfaceCapabilitiesKHR *pCaps) {
    if (pCaps == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto *surf = reinterpret_cast<SurfaceState *>(surface);
    if (!surf || !surf->layer)
        return VK_ERROR_SURFACE_LOST_KHR;
    const VkExtent2D ext = querySurfaceExtent(surf);
    pCaps->minImageCount = 2;
    pCaps->maxImageCount = kMaxSwapImages;
    pCaps->currentExtent = ext;
    pCaps->minImageExtent = ext;
    pCaps->maxImageExtent = ext;
    pCaps->maxImageArrayLayers = 1;
    pCaps->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    pCaps->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;

    pCaps->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
    pCaps->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                 VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_STORAGE_BIT;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice phys, const VkPhysicalDeviceSurfaceInfo2KHR *pInfo, VkSurfaceCapabilities2KHR *pCaps2) {
    if (pInfo == nullptr || pCaps2 == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return darwin_GetPhysicalDeviceSurfaceCapabilitiesKHR(phys, pInfo->surface, &pCaps2->surfaceCapabilities);
}

template <typename T> static VkResult surfaceFormats(VkSurfaceKHR handle, uint32_t *count, T *out) {
    const auto *surface = reinterpret_cast<SurfaceState *>(handle);
    if (!surface)
        return VK_ERROR_SURFACE_LOST_KHR;
    uint32_t n = 0;
    for (const auto &format : kFormats) {
        if (!surface->supports(format))
            continue;
        if (out) {
            if (n == *count)
                return VK_INCOMPLETE;
            if constexpr (std::is_same_v<T, VkSurfaceFormatKHR>)
                out[n] = format.vk;
            else
                out[n].surfaceFormat = format.vk;
        }
        ++n;
    }
    *count = n;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice,
                                                                                VkSurfaceKHR surface,
                                                                                uint32_t *count,
                                                                                VkSurfaceFormatKHR *out) {
    return surfaceFormats(surface, count, out);
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfaceFormats2KHR(
    VkPhysicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR *info, uint32_t *count, VkSurfaceFormat2KHR *out) {
    return surfaceFormats(info->surface, count, out);
}

static const VkPresentModeKHR kSupportedPresentModes[] {
    VK_PRESENT_MODE_FIFO_KHR,
};

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice,
                                                                                     VkSurfaceKHR,
                                                                                     uint32_t *pCount,
                                                                                     VkPresentModeKHR *pModes) {
    return enumerate(kSupportedPresentModes, std::size(kSupportedPresentModes), pCount, pModes);
}

struct PresentQueue {
    VkQueue queue;
    simple_mtx_t *lock;
    const VkPresentInfoKHR *pending = nullptr;
    uint32_t family = 0;
    VkDevice device = nvk_darwin_queue_device(queue, &family);
    const vk_device_dispatch_table *vk = nvk_darwin_dispatch(device);

    VkResult submit(VkCommandBuffer cmd, VkFence fence) {
        VkSubmitInfo info {};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.waitSemaphoreCount = pending ? pending->waitSemaphoreCount : 0;
        STACK_ARRAY(VkPipelineStageFlags, stages, info.waitSemaphoreCount);
        if (!stages)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        std::fill_n(stages, info.waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        info.pWaitSemaphores = pending ? pending->pWaitSemaphores : nullptr;
        info.pWaitDstStageMask = stages;
        info.commandBufferCount = cmd ? 1 : 0;
        info.pCommandBuffers = &cmd;
        if (lock)
            simple_mtx_lock(lock);
        VkResult result = vk->QueueSubmit(queue, 1, &info, fence);
        if (lock)
            simple_mtx_unlock(lock);
        STACK_ARRAY_FINISH(stages);
        if (result == VK_SUCCESS)
            pending = nullptr;
        return result;
    }
};

struct PresentCopy {
    PresentQueue &queue;
    IOSurfaceRef surface;
    VkDevice device = queue.device;
    const vk_device_dispatch_table *vk = queue.vk;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    ~PresentCopy() {
        if (fence)
            vk->DestroyFence(device, fence, nullptr);
        if (pool)
            vk->DestroyCommandPool(device, pool, nullptr);
        if (buffer)
            vk->DestroyBuffer(device, buffer, nullptr);
        if (memory)
            vk->FreeMemory(device, memory, nullptr);
    }

    VkResult run(VkImage image, VkImageLayout layout, VkExtent2D extent, uint32_t bpp) {
        void *base = IOSurfaceGetBaseAddress(surface);
        size_t pitch = IOSurfaceGetBytesPerRow(surface);
        size_t size = IOSurfaceGetAllocSize(surface);
        const size_t rowBytes = size_t(extent.width) * bpp;
        if (!base ||
            !pitch ||
            pitch < rowBytes ||
            pitch % bpp ||
            pitch / bpp > UINT32_MAX ||
            extent.height > size / pitch ||
            IOSurfaceGetBytesPerElement(surface) != bpp)
            return VK_ERROR_SURFACE_LOST_KHR;

        VkBufferCreateInfo buf {};
        buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf.size = pitch * extent.height;
        buf.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkResult result = vk->CreateBuffer(device, &buf, nullptr, &buffer);
        if (result != VK_SUCCESS)
            return result;
        VkMemoryRequirements req {};
        vk->GetBufferMemoryRequirements(device, buffer, &req);
        VkMemoryAllocateInfo alloc {};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.memoryTypeIndex =
            nvk_darwin_memory_type(device,
                                   req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                   VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (alloc.memoryTypeIndex == UINT32_MAX)
            return VK_ERROR_FEATURE_NOT_PRESENT;
        alloc.allocationSize = req.size;
        result = req.size <= size ? nvk_darwin_import_userptr(device, &alloc, base, &memory)
                                  : VK_ERROR_INVALID_EXTERNAL_HANDLE;
        // IOSurface can expose a sub-page allocation which cannot be pinned as a GPU page.
        bool staging = result == VK_ERROR_INVALID_EXTERNAL_HANDLE;
        if (staging)
            result = vk->AllocateMemory(device, &alloc, nullptr, &memory);
        if (result != VK_SUCCESS)
            return result;
        result = vk->BindBufferMemory(device, buffer, memory, 0);
        if (result != VK_SUCCESS)
            return result;

        VkCommandPoolCreateInfo poolInfo {};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = queue.family;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        result = vk->CreateCommandPool(device, &poolInfo, nullptr, &pool);
        if (result != VK_SUCCESS)
            return result;
        VkCommandBufferAllocateInfo cmdInfo {};
        cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmdInfo.commandPool = pool;
        cmdInfo.commandBufferCount = 1;
        cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        VkCommandBuffer cmd;
        result = vk->AllocateCommandBuffers(device, &cmdInfo, &cmd);
        if (result != VK_SUCCESS)
            return result;
        VkCommandBufferBeginInfo begin {};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = vk->BeginCommandBuffer(cmd, &begin);
        if (result != VK_SUCCESS)
            return result;
        VkImageMemoryBarrier barrier {};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = layout;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = VkImageSubresourceRange {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vk->CmdPipelineBarrier(cmd,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0,
                               0,
                               nullptr,
                               0,
                               nullptr,
                               1,
                               &barrier);
        VkBufferImageCopy region {};
        region.bufferRowLength = pitch / bpp;
        region.imageSubresource = VkImageSubresourceLayers {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = VkExtent3D {extent.width, extent.height, 1};
        vk->CmdCopyImageToBuffer(cmd, image, barrier.newLayout, buffer, 1, &region);
        std::swap(barrier.oldLayout, barrier.newLayout);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        VkMemoryBarrier visible {};
        visible.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        visible.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        visible.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vk->CmdPipelineBarrier(cmd,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                               0,
                               1,
                               &visible,
                               0,
                               nullptr,
                               1,
                               &barrier);
        result = vk->EndCommandBuffer(cmd);
        if (result != VK_SUCCESS)
            return result;

        VkFenceCreateInfo fenceInfo {};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        result = vk->CreateFence(device, &fenceInfo, nullptr, &fence);
        if (result != VK_SUCCESS)
            return result;
        result = queue.submit(cmd, fence);
        if (result != VK_SUCCESS)
            return result;
        do {
            result = vk->WaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        } while (result == VK_TIMEOUT);
        if (result != VK_SUCCESS)
            return result;
        if (staging) {
            void *mapped = nullptr;
            result = vk->MapMemory(device, memory, 0, buf.size, 0, &mapped);
            if (result != VK_SUCCESS)
                return result;
            for (size_t i = 0; i < extent.height; ++i)
                memcpy(static_cast<char *>(base) + pitch * i, static_cast<char *>(mapped) + pitch * i, rowBytes);
            vk->UnmapMemory(device, memory);
        }
        return VK_SUCCESS;
    }
};

static VkResult presentImage(
    PresentQueue &queue, CAMetalLayer *layer, VkImage image, VkImageLayout layout, VkExtent2D extent, uint32_t bpp) {
    @autoreleasepool {
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        IOSurfaceRef surface = drawable.texture.iosurface;
        if (!surface)
            return VK_ERROR_SURFACE_LOST_KHR;
        if (IOSurfaceGetWidth(surface) != extent.width || IOSurfaceGetHeight(surface) != extent.height)
            return VK_ERROR_OUT_OF_DATE_KHR;
        if (IOSurfaceLock(surface, 0, nullptr) != kIOReturnSuccess)
            return VK_ERROR_SURFACE_LOST_KHR;
        VkResult result;
        {
            PresentCopy copy {queue, surface};
            result = copy.run(image, layout, extent, bpp);
        }
        IOReturn unlock = IOSurfaceUnlock(surface, 0, nullptr);
        if (result != VK_SUCCESS)
            return result;
        if (unlock != kIOReturnSuccess)
            return VK_ERROR_SURFACE_LOST_KHR;
        [drawable present];
        return VK_SUCCESS;
    }
}

extern "C" __attribute__((visibility("default"))) VkResult nvk_wsi_present_zink(VkQueue handle,
                                                                                simple_mtx_t *queueLock,
                                                                                void *metalLayer,
                                                                                VkImage image,
                                                                                VkImageLayout layout,
                                                                                uint32_t width,
                                                                                uint32_t height,
                                                                                int interval) {
    if (!handle || !queueLock || !metalLayer || !image)
        return VK_ERROR_INITIALIZATION_FAILED;
    PresentQueue queue {handle, queueLock};
    CAMetalLayer *layer = (__bridge CAMetalLayer *)metalLayer;
    if (!layer.device)
        layer.device = findMetalDevice(nvk_darwin_registry_id(queue.device));
    if (!layer.device)
        return VK_ERROR_SURFACE_LOST_KHR;
    if (layer.pixelFormat != MTLPixelFormatBGRA8Unorm)
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    if (layer.displaySyncEnabled != (interval > 0))
        layer.displaySyncEnabled = interval > 0;
    if (!CGSizeEqualToSize(layer.drawableSize, CGSizeMake(width, height)))
        layer.drawableSize = CGSizeMake(width, height);
    return presentImage(queue, layer, image, layout, VkExtent2D {width, height}, 4);
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_CreateSwapchainKHR(VkDevice device,
                                                                const VkSwapchainCreateInfoKHR *pCreateInfo,
                                                                const VkAllocationCallbacks *,
                                                                VkSwapchainKHR *pSwapchain) {
    if (!device || pCreateInfo == nullptr || pSwapchain == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto *surf = reinterpret_cast<SurfaceState *>(pCreateInfo->surface);
    if (surf == nullptr || surf->layer == nil) {
        return VK_ERROR_SURFACE_LOST_KHR;
    }

    if (auto *old = reinterpret_cast<SwapchainState *>(pCreateInfo->oldSwapchain)) {
        std::lock_guard<std::mutex> guard(old->lock);
        old->retired = true;
        old->available.notify_all();
    }
    const uint32_t imgCount = pCreateInfo->minImageCount;
    if (pCreateInfo->presentMode != VK_PRESENT_MODE_FIFO_KHR ||
        imgCount < 2 ||
        imgCount > kMaxSwapImages ||
        pCreateInfo->imageArrayLayers != 1 ||
        pCreateInfo->flags ||
        !pCreateInfo->imageExtent.width ||
        !pCreateInfo->imageExtent.height)
        return VK_ERROR_INITIALIZATION_FAILED;
    const auto *format = std::find_if(std::begin(kFormats), std::end(kFormats), [&](const auto &f) {
        return surf->supports(f) &&
               f.vk.format == pCreateInfo->imageFormat &&
               f.vk.colorSpace == pCreateInfo->imageColorSpace;
    });
    if (format == std::end(kFormats))
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    CAMetalLayer *layer = surf->layer;
    if (!layer.device)
        layer.device = findMetalDevice(nvk_darwin_registry_id(device));
    if (!layer.device)
        return VK_ERROR_SURFACE_LOST_KHR;
    const auto *vk = nvk_darwin_dispatch(device);
    auto *sc = new SwapchainState();
    sc->device = device;
    sc->surface = surf;
    sc->format = format;
    sc->extent = pCreateInfo->imageExtent;
    sc->slots.resize(imgCount);

    for (uint32_t i = 0; i < imgCount; ++i) {
        VkImageCreateInfo ici {};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = format->vk.format;
        ici.extent = VkExtent3D {sc->extent.width, sc->extent.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = std::max<uint32_t>(1U, pCreateInfo->imageArrayLayers);
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = pCreateInfo->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = pCreateInfo->imageSharingMode;
        ici.queueFamilyIndexCount = pCreateInfo->queueFamilyIndexCount;
        ici.pQueueFamilyIndices = pCreateInfo->pQueueFamilyIndices;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkResult result = vk->CreateImage(device, &ici, nullptr, &sc->slots[i].image);
        if (result != VK_SUCCESS) {
            delete sc;
            return result;
        }

        VkMemoryRequirements req {};
        vk->GetImageMemoryRequirements(device, sc->slots[i].image, &req);
        uint32_t mt = nvk_darwin_memory_type(device, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (mt == UINT32_MAX) {
            mt = nvk_darwin_memory_type(device, req.memoryTypeBits, 0, 0);
        }
        if (mt == UINT32_MAX) {
            delete sc;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }

        VkMemoryDedicatedAllocateInfo dai {};
        dai.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dai.image = sc->slots[i].image;

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &dai;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;

        result = vk->AllocateMemory(device, &mai, nullptr, &sc->slots[i].memory);
        if (result == VK_SUCCESS)
            result = vk->BindImageMemory(device, sc->slots[i].image, sc->slots[i].memory, 0);
        if (result != VK_SUCCESS) {
            delete sc;
            return result;
        }
    }
    const bool extended = pCreateInfo->imageColorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
    CGColorSpaceRef colorspace =
        CGColorSpaceCreateWithName(extended ? kCGColorSpaceExtendedLinearSRGB : kCGColorSpaceSRGB);
    if (!colorspace) {
        delete sc;
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    layer.colorspace = colorspace;
    CGColorSpaceRelease(colorspace);
    layer.wantsExtendedDynamicRangeContent = extended;
    layer.pixelFormat = format->metal;
    layer.opaque = pCreateInfo->compositeAlpha == VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    layer.displaySyncEnabled = YES;
    layer.drawableSize = CGSizeMake(sc->extent.width, sc->extent.height);
    *pSwapchain = reinterpret_cast<VkSwapchainKHR>(sc);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL darwin_DestroySwapchainKHR(VkDevice,
                                                             VkSwapchainKHR handle,
                                                             const VkAllocationCallbacks *) {
    delete reinterpret_cast<SwapchainState *>(handle);
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetSwapchainImagesKHR(VkDevice,
                                                                   VkSwapchainKHR swapchain,
                                                                   uint32_t *pCount,
                                                                   VkImage *pImages) {
    auto *sc = reinterpret_cast<SwapchainState *>(swapchain);
    if (sc == nullptr || pCount == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t total = static_cast<uint32_t>(sc->slots.size());
    if (pImages == nullptr) {
        *pCount = total;
        return VK_SUCCESS;
    }
    const uint32_t copyN = std::min<uint32_t>(*pCount, total);
    for (uint32_t i = 0; i < copyN; ++i) {
        pImages[i] = sc->slots[i].image;
    }
    *pCount = copyN;
    return (copyN < total) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_AcquireNextImageKHR(VkDevice device,
                                                                 VkSwapchainKHR swapchain,
                                                                 uint64_t timeout,
                                                                 VkSemaphore semaphore,
                                                                 VkFence fence,
                                                                 uint32_t *index) {
    auto *sc = reinterpret_cast<SwapchainState *>(swapchain);
    if (!sc || !index || sc->device != device)
        return VK_ERROR_INITIALIZATION_FAILED;
    std::unique_lock<std::mutex> guard(sc->lock);
    auto ready = [sc] {
        return sc->retired ||
               std::any_of(sc->slots.begin(), sc->slots.end(), [](auto &slot) { return !slot.acquired; });
    };
    if (!ready()) {
        if (!timeout)
            return VK_NOT_READY;
        if (timeout == UINT64_MAX)
            sc->available.wait(guard, ready);
        else if (!sc->available.wait_for(
                     guard, std::chrono::nanoseconds(std::min<uint64_t>(timeout, INT64_MAX)), ready))
            return VK_TIMEOUT;
    }
    if (sc->retired)
        return sc->presentError == VK_SUCCESS ? VK_ERROR_OUT_OF_DATE_KHR : sc->presentError;
    const VkExtent2D current = querySurfaceExtent(sc->surface);
    if (current.width != sc->extent.width || current.height != sc->extent.height)
        return VK_ERROR_OUT_OF_DATE_KHR;
    VkResult result = nvk_darwin_acquire(device, semaphore, fence);
    if (result != VK_SUCCESS)
        return result;
    while (sc->slots[sc->next].acquired)
        sc->next = (sc->next + 1) % sc->slots.size();
    *index = sc->next;
    sc->slots[*index].acquired = true;
    sc->next = (sc->next + 1) % sc->slots.size();
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_AcquireNextImage2KHR(VkDevice device,
                                                                  const VkAcquireNextImageInfoKHR *pInfo,
                                                                  uint32_t *pImageIndex) {
    if (pInfo == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return darwin_AcquireNextImageKHR(
        device, pInfo->swapchain, pInfo->timeout, pInfo->semaphore, pInfo->fence, pImageIndex);
}

static VkResult enqueuePresent(VkQueue queue, const VkPresentInfoKHR *info, VkResult *results) {
    PresentQueue present {queue, nullptr, info};
    VkResult overall = VK_SUCCESS;
    for (uint32_t i = 0; i < info->swapchainCount; ++i) {
        auto *sc = reinterpret_cast<SwapchainState *>(info->pSwapchains[i]);
        uint32_t idx = info->pImageIndices[i];
        if (!sc || sc->device != present.device || idx >= sc->slots.size())
            return VK_ERROR_INITIALIZATION_FAILED;
        VkResult result;
        {
            std::lock_guard<std::mutex> guard(sc->lock);
            result = sc->presentError;
            // Images acquired before replacement can still be presented on a compatible layer.
            if (result == VK_SUCCESS &&
                (!sc->slots[idx].acquired || (sc->retired && sc->surface->layer.pixelFormat != sc->format->metal)))
                result = VK_ERROR_OUT_OF_DATE_KHR;
        }
        if (result == VK_SUCCESS)
            result = presentImage(present,
                                  sc->surface->layer,
                                  sc->slots[idx].image,
                                  VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                  sc->extent,
                                  sc->format->bpp);
        if (result != VK_SUCCESS && result != VK_ERROR_OUT_OF_DATE_KHR && result != VK_ERROR_SURFACE_LOST_KHR) {
            if (!present.pending && result != VK_ERROR_DEVICE_LOST)
                result = nvk_darwin_present_lost(present.device);
            std::fill_n(results + i, info->swapchainCount - i, result);
            return result;
        }
        results[i] = result;
        if (overall == VK_SUCCESS || result == VK_ERROR_SURFACE_LOST_KHR)
            overall = result;
    }
    // A resize or lost surface can reject every image before the first copy consumes the waits.
    if (present.pending && info->waitSemaphoreCount) {
        VkResult result = present.submit(VK_NULL_HANDLE, VK_NULL_HANDLE);
        if (result != VK_SUCCESS)
            return result;
    }
    return overall;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *info) {
    if (!info || !queue)
        return VK_ERROR_INITIALIZATION_FAILED;
    STACK_ARRAY(VkResult, scratch, info->pResults ? 0 : info->swapchainCount);
    if (!scratch)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult *results = info->pResults ? info->pResults : scratch;
    const VkResult overall = enqueuePresent(queue, info, results);
    // Pre-submit allocation failures leave every acquisition and wait intact.
    if (overall == VK_SUCCESS ||
        overall == VK_ERROR_OUT_OF_DATE_KHR ||
        overall == VK_ERROR_SURFACE_LOST_KHR ||
        overall == VK_ERROR_DEVICE_LOST) {
        for (uint32_t i = 0; i < info->swapchainCount; ++i) {
            auto *sc = reinterpret_cast<SwapchainState *>(info->pSwapchains[i]);
            std::lock_guard<std::mutex> guard(sc->lock);
            sc->slots[info->pImageIndices[i]].acquired = false;
            const VkResult result = overall == VK_ERROR_DEVICE_LOST ? overall : results[i];
            if (result == VK_SUCCESS) {
                sc->available.notify_one();
            } else {
                sc->retired = true;
                sc->presentError = result;
                sc->available.notify_all();
            }
        }
    }
    STACK_ARRAY_FINISH(scratch);
    return overall;
}

static VKAPI_ATTR VkResult VKAPI_CALL
darwin_GetDeviceGroupPresentCapabilitiesKHR(VkDevice, VkDeviceGroupPresentCapabilitiesKHR *pCaps) {
    if (pCaps == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(pCaps->presentMask, 0, sizeof(pCaps->presentMask));
    pCaps->presentMask[0] = 1U;
    pCaps->modes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
darwin_GetDeviceGroupSurfacePresentModesKHR(VkDevice, VkSurfaceKHR, VkDeviceGroupPresentModeFlagsKHR *pModes) {
    if (pModes != nullptr) {
        *pModes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDevicePresentRectanglesKHR(VkPhysicalDevice,
                                                                                   VkSurfaceKHR surface,
                                                                                   uint32_t *pRectCount,
                                                                                   VkRect2D *pRects) {
    if (pRectCount == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pRects == nullptr) {
        *pRectCount = 1;
        return VK_SUCCESS;
    }
    if (*pRectCount == 0) {
        return VK_INCOMPLETE;
    }
    auto *surf = reinterpret_cast<SurfaceState *>(surface);
    pRects[0].offset = VkOffset2D {0, 0};
    pRects[0].extent = querySurfaceExtent(surf);
    *pRectCount = 1;
    return VK_SUCCESS;
}

extern "C" {
extern const vk_instance_entrypoint_table wsi_instance_entrypoints {
    .DestroySurfaceKHR = darwin_DestroySurfaceKHR,
    .CreateMacOSSurfaceMVK = darwin_CreateMacOSSurfaceMVK,
    .CreateMetalSurfaceEXT = darwin_CreateMetalSurfaceEXT,
};

extern const vk_physical_device_entrypoint_table wsi_physical_device_entrypoints {
    .GetPhysicalDeviceSurfaceSupportKHR = nvk_darwin_surface_support,
    .GetPhysicalDeviceSurfaceCapabilitiesKHR = darwin_GetPhysicalDeviceSurfaceCapabilitiesKHR,
    .GetPhysicalDeviceSurfaceFormatsKHR = darwin_GetPhysicalDeviceSurfaceFormatsKHR,
    .GetPhysicalDeviceSurfacePresentModesKHR = darwin_GetPhysicalDeviceSurfacePresentModesKHR,
    .GetPhysicalDevicePresentRectanglesKHR = darwin_GetPhysicalDevicePresentRectanglesKHR,
    .GetPhysicalDeviceSurfaceCapabilities2KHR = darwin_GetPhysicalDeviceSurfaceCapabilities2KHR,
    .GetPhysicalDeviceSurfaceFormats2KHR = darwin_GetPhysicalDeviceSurfaceFormats2KHR,
};

extern const vk_device_entrypoint_table wsi_device_entrypoints {
    .CreateSwapchainKHR = darwin_CreateSwapchainKHR,
    .DestroySwapchainKHR = darwin_DestroySwapchainKHR,
    .GetSwapchainImagesKHR = darwin_GetSwapchainImagesKHR,
    .AcquireNextImageKHR = darwin_AcquireNextImageKHR,
    .QueuePresentKHR = darwin_QueuePresentKHR,
    .GetDeviceGroupPresentCapabilitiesKHR = darwin_GetDeviceGroupPresentCapabilitiesKHR,
    .GetDeviceGroupSurfacePresentModesKHR = darwin_GetDeviceGroupSurfacePresentModesKHR,
    .AcquireNextImage2KHR = darwin_AcquireNextImage2KHR,
};
}
