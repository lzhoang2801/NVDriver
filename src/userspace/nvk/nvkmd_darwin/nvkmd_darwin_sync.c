//
// nvkmd_darwin_sync.c
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvkmd_darwin.h"
#include "util/os_time.h"
#include <time.h>

static uint64_t completed(const struct nvkmd_darwin_sync *s) {
    return __atomic_load_n(s->slot.cpu_ptr, __ATOMIC_ACQUIRE);
}

void nvkmd_darwin_sync_notify_all(struct nvkmd_darwin_dev *dev) {
    pthread_mutex_lock(&dev->sync_mutex);
    pthread_cond_broadcast(&dev->sync_cond);
    pthread_mutex_unlock(&dev->sync_mutex);
}

static VkResult sync_type_init(struct vk_device *device, struct vk_sync *sync, uint64_t value) {
    struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(sync);
    s->dev = nvkmd_darwin_sync_resolve_dev(device);
    if (!s->dev)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (nvkmd_darwin_dev_is_lost(s->dev))
        return VK_ERROR_DEVICE_LOST;
    if (!nvkmd_darwin_dev_alloc_sem_slot(s->dev, &s->slot))
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    s->submitted_value = value;
    s->pending_binary = value != 0;
    __atomic_store_n(s->slot.cpu_ptr, value, __ATOMIC_RELEASE);
    return VK_SUCCESS;
}

static void sync_type_finish(struct vk_device *device, struct vk_sync *sync) {
    struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(sync);
    nvkmd_darwin_release_slot(s->dev, s->slot.slot_index);
}

// Binary resets retire the payload without rolling the GPU counter back under outstanding readers.
static VkResult sync_type_reset(struct vk_device *device, struct vk_sync *sync) {
    struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(sync);
    pthread_mutex_lock(&s->dev->sync_mutex);
    s->pending_binary = false;
    pthread_mutex_unlock(&s->dev->sync_mutex);
    return VK_SUCCESS;
}

static VkResult sync_type_move(struct vk_device *device, struct vk_sync *dst, struct vk_sync *src) {
    struct nvkmd_darwin_sync *d = nvkmd_darwin_sync(dst);
    struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(src);
    pthread_mutex_lock(&s->dev->sync_mutex);
    struct nvkmd_darwin_sem_slot tmp = d->slot;
    d->slot = s->slot;
    s->slot = tmp;
    d->submitted_value = s->submitted_value;
    d->pending_binary = s->pending_binary;
    s->submitted_value = completed(s);
    s->pending_binary = false;
    pthread_mutex_unlock(&s->dev->sync_mutex);
    return VK_SUCCESS;
}

static VkResult sync_type_get_value(struct vk_device *device, struct vk_sync *sync, uint64_t *value) {
    struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(sync);
    if (nvkmd_darwin_dev_is_lost(s->dev))
        return VK_ERROR_DEVICE_LOST;
    *value = completed(s);
    return VK_SUCCESS;
}

void nvkmd_darwin_sync_mark_submitted(struct nvkmd_darwin_sync *s, uint64_t value) {
    pthread_mutex_lock(&s->dev->sync_mutex);
    if (s->base.flags & VK_SYNC_IS_TIMELINE) {
        if (value > s->submitted_value)
            s->submitted_value = value;
    } else {
        ++s->submitted_value;
        s->pending_binary = true;
    }
    pthread_cond_broadcast(&s->dev->sync_cond);
    pthread_mutex_unlock(&s->dev->sync_mutex);
}

VkResult nvkmd_darwin_sync_cpu_signal(struct nvkmd_darwin_sync *s, uint64_t value) {
    if (nvkmd_darwin_dev_is_lost(s->dev))
        return VK_ERROR_DEVICE_LOST;
    pthread_mutex_lock(&s->dev->sync_mutex);
    if (!(s->base.flags & VK_SYNC_IS_TIMELINE)) {
        value = s->submitted_value + 1;
        s->pending_binary = true;
    }
    if (value > s->submitted_value)
        s->submitted_value = value;
    if (value > completed(s))
        __atomic_store_n(s->slot.cpu_ptr, value, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&s->dev->sync_cond);
    pthread_mutex_unlock(&s->dev->sync_mutex);
    return VK_SUCCESS;
}

static VkResult sync_type_signal(struct vk_device *device, struct vk_sync *sync, uint64_t value) {
    return nvkmd_darwin_sync_cpu_signal(nvkmd_darwin_sync(sync), value);
}

static bool waits_satisfied(uint32_t count, const struct vk_sync_wait *waits, enum vk_sync_wait_flags flags) {
    const bool any = flags & VK_SYNC_WAIT_ANY;
    for (uint32_t i = 0; i < count; ++i) {
        const struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(waits[i].sync);
        const bool timeline = s->base.flags & VK_SYNC_IS_TIMELINE;
        const uint64_t target = timeline ? waits[i].wait_value : s->submitted_value;
        const uint64_t progress = (flags & VK_SYNC_WAIT_PENDING) ? s->submitted_value : completed(s);
        const bool ready = (timeline || s->pending_binary) && progress >= target;
        if (ready == any)
            return any;
    }
    return !any;
}

VkResult nvkmd_darwin_sync_cpu_wait(struct nvkmd_darwin_dev *dev,
                                    uint32_t count,
                                    const struct vk_sync_wait *waits,
                                    enum vk_sync_wait_flags flags,
                                    uint64_t deadline) {
    if (!count)
        return VK_SUCCESS;
    VkResult result = VK_SUCCESS;
    pthread_mutex_lock(&dev->sync_mutex);
    for (;;) {
        if (nvkmd_darwin_dev_is_lost(dev)) {
            result = VK_ERROR_DEVICE_LOST;
            break;
        }
        if (waits_satisfied(count, waits, flags))
            break;
        const uint64_t now = os_time_get_nano();
        if (now >= deadline) {
            result = VK_TIMEOUT;
            break;
        }
        // The reset generation and GPU writes can change without a callback on this queue.
        const uint64_t interval = MIN2(deadline - now, 2000000ULL);
        const struct timespec timeout = {.tv_nsec = (long)interval};
        pthread_cond_timedwait_relative_np(&dev->sync_cond, &dev->sync_mutex, &timeout);
    }
    pthread_mutex_unlock(&dev->sync_mutex);
    return result;
}

static VkResult sync_type_wait_many(struct vk_device *device,
                                    uint32_t count,
                                    const struct vk_sync_wait *waits,
                                    enum vk_sync_wait_flags flags,
                                    uint64_t deadline) {
    if (!count)
        return VK_SUCCESS;
    return nvkmd_darwin_sync_cpu_wait(nvkmd_darwin_sync(waits[0].sync)->dev, count, waits, flags, deadline);
}

struct vk_sync_type nvkmd_darwin_sync_get_type(void) {
    // Mesa owns wait-before-signal ordering. IOAccel accepts only submitted dependencies.
    return (struct vk_sync_type) {
        .size = sizeof(struct nvkmd_darwin_sync),
        .features = VK_SYNC_FEATURE_BINARY |
                    VK_SYNC_FEATURE_TIMELINE |
                    VK_SYNC_FEATURE_GPU_WAIT |
                    VK_SYNC_FEATURE_GPU_MULTI_WAIT |
                    VK_SYNC_FEATURE_CPU_WAIT |
                    VK_SYNC_FEATURE_CPU_RESET |
                    VK_SYNC_FEATURE_CPU_SIGNAL |
                    VK_SYNC_FEATURE_WAIT_ANY |
                    VK_SYNC_FEATURE_WAIT_PENDING,
        .init = sync_type_init,
        .finish = sync_type_finish,
        .signal = sync_type_signal,
        .get_value = sync_type_get_value,
        .reset = sync_type_reset,
        .move = sync_type_move,
        .wait_many = sync_type_wait_many,
    };
}
