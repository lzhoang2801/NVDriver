//
// nvkmd_darwin_dev.c
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvkmd_darwin.h"

#include "vk_log.h"

#include <time.h>
#include <stdlib.h>
#include <string.h>

void nvkmd_darwin_dev_mark_lost(struct nvkmd_darwin_dev *dev) {
    if (!dev)
        return;
    __atomic_store_n(&dev->device_lost, 1U, __ATOMIC_RELEASE);
    nvkmd_darwin_sync_notify_all(dev);
}

bool nvkmd_darwin_dev_is_lost(struct nvkmd_darwin_dev *dev) {
    if (!dev)
        return true;
    if (__atomic_load_n(&dev->device_lost, __ATOMIC_ACQUIRE) != 0U)
        return true;
    if (dev->status_page && dev->status_page->magic == kNVStatusPageMagic) {
        const uint32_t gen = __atomic_load_n(&dev->status_page->channelResetGen, __ATOMIC_ACQUIRE);
        if (gen != dev->initial_reset_gen) {
            // Callers can hold sync_mutex.
            __atomic_store_n(&dev->device_lost, 1U, __ATOMIC_RELEASE);
            return true;
        }
    }
    return false;
}

bool nvkmd_darwin_dev_alloc_sem_slot(struct nvkmd_darwin_dev *dev, struct nvkmd_darwin_sem_slot *out_slot) {
    if (!dev || !out_slot || !dev->sem_slab)
        return false;

    pthread_mutex_lock(&dev->sem_lock);
    const uint32_t word_count = NVKMD_DARWIN_SEM_SLAB_SLOTS / 64U;
    for (uint32_t w = 0; w < word_count; w++) {
        uint64_t free_mask = ~dev->sem_slot_bitmap[w];
        if (free_mask == 0ULL)
            continue;
        const uint32_t bit = (uint32_t)__builtin_ctzll(free_mask);
        dev->sem_slot_bitmap[w] |= (1ULL << bit);
        const uint32_t idx = w * 64U + bit;
        dev->sem_refs[idx] = 1;
        pthread_mutex_unlock(&dev->sem_lock);

        const uint64_t byte_off = (uint64_t)idx * 16ULL;
        volatile uint64_t *cpu = (volatile uint64_t *)((uint8_t *)dev->sem_slab->map + byte_off);
        cpu[0] = 0ULL;
        cpu[1] = 0ULL;
        out_slot->slot_index = idx;
        out_slot->gpu_va = dev->sem_slab->va->addr + byte_off;
        out_slot->cpu_ptr = cpu;
        return true;
    }
    pthread_mutex_unlock(&dev->sem_lock);
    return false;
}

void nvkmd_darwin_release_slot(struct nvkmd_darwin_dev *dev, uint32_t index) {
    if (__atomic_sub_fetch(&dev->sem_refs[index], 1U, __ATOMIC_ACQ_REL) != 0)
        return;
    pthread_mutex_lock(&dev->sem_lock);
    dev->sem_slot_bitmap[index / 64U] &= ~(1ULL << (index % 64U));
    pthread_mutex_unlock(&dev->sem_lock);
}

VkResult nvkmd_darwin_create_dev(struct nvkmd_pdev *_pdev, struct vk_object_base *log_obj, struct nvkmd_dev **dev_out) {
    struct nvkmd_darwin_pdev *pdev = nvkmd_darwin_pdev(_pdev);
    const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();
    if (!ioa->available)
        return VK_ERROR_INITIALIZATION_FAILED;

    struct nvkmd_darwin_dev *dev = calloc(1, sizeof(*dev));
    if (!dev)
        return VK_ERROR_OUT_OF_HOST_MEMORY;

    dev->base.ops = &nvkmd_darwin_dev_ops;
    dev->base.pdev = &pdev->base;
    dev->base.va_start = pdev->hw_info.vaStart;
    dev->base.va_end = pdev->hw_info.replayVaEnd;

    list_inithead(&dev->base.mems);
    simple_mtx_init(&dev->base.mems_mutex, mtx_plain);
    pthread_mutex_init(&dev->sem_lock, NULL);
    pthread_mutex_init(&dev->sync_mutex, NULL);
    pthread_cond_init(&dev->sync_cond, NULL);

    VkResult result = VK_ERROR_INITIALIZATION_FAILED;
    dev->accel_dev = ioa->device_create_with_api(pdev->service, "Vulkan");
    if (!dev->accel_dev) {
        result = vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED, "Failed to open IOAccelerator device");
        goto fail;
    }

    dev->accel_shared = ioa->shared_create(dev->accel_dev);
    if (!dev->accel_shared) {
        result = vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED, "Failed to create IOAccelerator shared client");
        goto fail;
    }

    dev->shared_conn = ioa->shared_get_connect(dev->accel_shared);

    NVAccelNewResourceArgs st_args;
    memset(&st_args, 0, sizeof(st_args));
    st_args.base.data.type = NV_IOACCEL_RES_TYPE_SYSMEM;
    st_args.base.data.sysmem_size = 4096;
    st_args.base.data.version_tag = 1;
    st_args.base.data.virtual_size = 4096;
    st_args.base.data.resident_size = 4096;
    st_args.nvMagic = kNVResArgsMagic;
    st_args.nvFlags = kNVResFlagStatusPage;

    dev->status_res = ioa->resource_create(dev->accel_shared, &st_args, sizeof(st_args));
    if (dev->status_res) {
        NVResourceInfoReturn info;
        memset(&info, 0, sizeof(info));
        if (ioa->resource_get_info(dev->status_res, &info, sizeof(info)) &&
            info.magic == kNVResInfoMagic &&
            (info.flags & kNVResInfoFlagStatusMapped) &&
            info.bar1UserVa != 0) {
            const NVSharedStatusPage *sp = (const NVSharedStatusPage *)(uintptr_t)info.bar1UserVa;
            if (sp->magic == kNVStatusPageMagic && sp->version == kNVStatusPageVersion) {
                dev->status_page = sp;
                dev->initial_reset_gen = __atomic_load_n(&sp->channelResetGen, __ATOMIC_ACQUIRE);
            }
        }
    }

    if (!dev->status_page) {
        result = vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED, "Channel reset status page unavailable");
        goto fail;
    }

    result = nvkmd_dev_alloc_mapped_mem(&dev->base,
                                        log_obj,
                                        NVKMD_DARWIN_SEM_SLAB_SLOTS * 16ULL,
                                        _pdev->bind_align_B,
                                        NVKMD_MEM_GART,
                                        NVKMD_MEM_MAP_RDWR,
                                        &dev->sem_slab);
    if (result != VK_SUCCESS)
        goto fail;

    dev->completion_dq = dispatch_queue_create("com.lzhoang2801.nvkmd_darwin.completion", DISPATCH_QUEUE_SERIAL);
    if (!dev->completion_dq) {
        result = vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
        goto fail;
    }

    *dev_out = &dev->base;
    return VK_SUCCESS;

fail:
    nvkmd_dev_destroy(&dev->base);
    return result;
}

static void nvkmd_darwin_dev_destroy(struct nvkmd_dev *_dev) {
    struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_dev);
    const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

    if (dev->completion_dq)
        dispatch_release(dev->completion_dq);
    if (dev->sem_slab)
        nvkmd_mem_unref(dev->sem_slab);
    if (dev->status_res)
        ioa->resource_release(dev->status_res);
    if (dev->accel_shared)
        ioa->shared_release(dev->accel_shared);
    if (dev->accel_dev)
        ioa->device_release(dev->accel_dev);

    pthread_cond_destroy(&dev->sync_cond);
    pthread_mutex_destroy(&dev->sync_mutex);
    pthread_mutex_destroy(&dev->sem_lock);
    simple_mtx_destroy(&dev->base.mems_mutex);
    free(dev);
}

static uint64_t nvkmd_darwin_dev_get_gpu_timestamp(struct nvkmd_dev *_dev) {
    struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_dev);

    if (dev->status_page && dev->status_page->magic == kNVStatusPageMagic) {
        for (int tries = 0; tries < 4; tries++) {
            const uint32_t s1 = __atomic_load_n(&dev->status_page->ptimerSeq, __ATOMIC_ACQUIRE);
            if (s1 & 1U)
                continue;
            const uint64_t calib_host = dev->status_page->ptimerCalibHostNs;
            const uint64_t calib_gpu = dev->status_page->ptimerCalibGpuNs;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const uint32_t s2 = __atomic_load_n(&dev->status_page->ptimerSeq, __ATOMIC_ACQUIRE);
            if (s1 == s2 && calib_gpu != 0 && calib_host != 0) {
                const uint64_t now_host = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                if (now_host >= calib_host)
                    return calib_gpu + (now_host - calib_host);
                return calib_gpu;
            }
        }
    }

    /* Direct kernel PTIMER read fallback. */
    uint64_t gpu_ns = 0;
    if (nvkmd_darwin_kabi_read_ptimer(dev->shared_conn, &gpu_ns) == kIOReturnSuccess)
        return gpu_ns;
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static int nvkmd_darwin_dev_get_drm_fd(struct nvkmd_dev *_dev) {
    (void)_dev;
    return -1;
}

const struct nvkmd_dev_ops nvkmd_darwin_dev_ops = {
    .destroy = nvkmd_darwin_dev_destroy,
    .get_gpu_timestamp = nvkmd_darwin_dev_get_gpu_timestamp,
    .get_drm_fd = nvkmd_darwin_dev_get_drm_fd,
    .alloc_mem = nvkmd_darwin_alloc_mem,
    .alloc_tiled_mem = nvkmd_darwin_alloc_tiled_mem,
    .import_dma_buf = nvkmd_darwin_import_dma_buf,
    .alloc_va = nvkmd_darwin_alloc_va,
    .create_ctx = nvkmd_darwin_create_ctx,
};
