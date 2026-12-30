//
// nvkmd_darwin.h
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVKMD_DARWIN_H
#define NVKMD_DARWIN_H 1

#include "nvkmd/nvkmd.h"
#include "vk_sync.h"
#include "util/list.h"

#include "NVGeForce/NVKernelDarwinABI.h"
#include "nvkmd_darwin_ioaccel.h"

#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVKMD_DARWIN_MAX_PUSH_PER_SUBMIT 512U
#define NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT 64U
#define NVKMD_DARWIN_CMD_RING_SIZE 32U
#define NVKMD_DARWIN_SEM_SLAB_SLOTS 4096U
#define NVKMD_DARWIN_CTRL_PB_BYTES (512U * 1024U)
#define NVKMD_DARWIN_CMD_SHMEM_BYTES (64U * 1024U)
#define NVKMD_DARWIN_SEG_SHMEM_BYTES (16U * 1024U)

struct nvkmd_darwin_pdev {
    struct nvkmd_pdev base;

    io_service_t service;
    uint64_t registry_id;
    NVKernelDeviceInfoOut hw_info;

    struct vk_sync_type sync_type;
    const struct vk_sync_type *sync_types[2];
};

NVKMD_DECL_SUBCLASS(pdev, darwin);

struct nvkmd_darwin_sem_slot {
    uint32_t slot_index;
    uint64_t gpu_va;
    volatile uint64_t *cpu_ptr;
};

struct nvkmd_darwin_dev {
    struct nvkmd_dev base;

    IOAccelDeviceRef accel_dev;
    IOAccelSharedRef accel_shared;
    io_connect_t shared_conn;

    /* Read-only kernel-updated status page (reset gen, PM gen, PTIMER calib) */
    IOAccelResourceRef status_res;
    const NVSharedStatusPage *status_page;
    uint32_t initial_reset_gen;

    struct nvkmd_mem *sem_slab;
    uint64_t sem_slot_bitmap[NVKMD_DARWIN_SEM_SLAB_SLOTS / 64U];
    pthread_mutex_t sem_lock;

    /* Global sync condition variable for CPU/timeline/wait-before-signal wakeups */
    pthread_mutex_t sync_mutex;
    pthread_cond_t sync_cond;

    /* Atomic device-lost flag triggered by channel reset or kernel error */
    uint32_t device_lost;

    uint32_t sem_refs[NVKMD_DARWIN_SEM_SLAB_SLOTS];

    /* Dedicated serial dispatch queue for IOAccelCommandQueue completion IRQs */
    dispatch_queue_t completion_dq;
};

NVKMD_DECL_SUBCLASS(dev, darwin);

struct nvkmd_darwin_va {
    struct nvkmd_va base;
    uint32_t va_handle_id;
    uint32_t kabi_flags;
};

NVKMD_DECL_SUBCLASS(va, darwin);

struct nvkmd_darwin_mem {
    struct nvkmd_mem base;

    IOAccelResourceRef resource;
    uint32_t resource_id;
    void *native_cpu_ptr;
    bool is_vram;
    bool is_bar1_wc;
};

NVKMD_DECL_SUBCLASS(mem, darwin);

struct nvkmd_darwin_sync {
    struct vk_sync base;

    struct nvkmd_darwin_dev *dev;
    struct nvkmd_darwin_sem_slot slot;

    uint64_t submitted_value;
    bool pending_binary;
};

static inline struct nvkmd_darwin_sync *nvkmd_darwin_sync(struct vk_sync *sync) {
    return container_of(sync, struct nvkmd_darwin_sync, base);
}

struct nvkmd_darwin_cmd_slot {
    void *cmd_addr;
    uint32_t cmd_size;
    uint32_t cmd_id;

    void *seg_addr;
    uint32_t seg_size;
    uint32_t seg_id;

    // The GPU can still access a payload after Mesa releases its sync object.
    uint32_t sem_slots[2 * NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT];
    uint32_t sem_count;
    bool in_flight;
    void *comp_block;
};

struct nvkmd_darwin_exec_ctx {
    struct nvkmd_ctx base;

    uint32_t submit_engine_flags;
    IOAccelCommandQueueRef queue;
    dispatch_block_t detach_callbacks;

    struct nvkmd_mem *ctrl_pb;

    /* Rotating IOAccelDeviceShmem pairs */
    struct nvkmd_darwin_cmd_slot ring[NVKMD_DARWIN_CMD_RING_SIZE];
    uint32_t ring_cursor;

    pthread_mutex_t comp_mutex;
    pthread_cond_t comp_cond;

    /* Queued ops prior to flush() */
    struct vk_sync_wait waits[NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT];
    uint32_t wait_count;
    struct vk_sync_signal signals[NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT];
    uint32_t signal_count;
    uint32_t exec_count;
    struct nvkmd_ctx_exec execs[NVKMD_DARWIN_MAX_PUSH_PER_SUBMIT];
};

NVKMD_DECL_SUBCLASS(ctx, darwin_exec);

/* Public entry points */
uint32_t nvkmd_darwin_enumerate_gpu_count(void);

VkResult nvkmd_darwin_try_create_pdev(uint32_t gpu_index,
                                      struct vk_object_base *log_obj,
                                      enum nvk_debug debug_flags,
                                      struct nvkmd_pdev **pdev_out);

/* Internal cross-file prototypes */
VkResult nvkmd_darwin_create_dev(struct nvkmd_pdev *pdev, struct vk_object_base *log_obj, struct nvkmd_dev **dev_out);

VkResult nvkmd_darwin_alloc_mem(struct nvkmd_dev *dev,
                                struct vk_object_base *log_obj,
                                uint64_t size_B,
                                uint64_t align_B,
                                enum nvkmd_mem_flags flags,
                                struct nvkmd_mem **mem_out);

VkResult nvkmd_darwin_alloc_tiled_mem(struct nvkmd_dev *dev,
                                      struct vk_object_base *log_obj,
                                      uint64_t size_B,
                                      uint64_t align_B,
                                      uint8_t pte_kind,
                                      uint16_t tile_mode,
                                      enum nvkmd_mem_flags flags,
                                      struct nvkmd_mem **mem_out);

VkResult nvkmd_darwin_import_dma_buf(
    struct nvkmd_dev *dev, struct vk_object_base *log_obj, int fd, uint64_t va_align_B, struct nvkmd_mem **mem_out);

VkResult nvkmd_darwin_alloc_va(struct nvkmd_dev *dev,
                               struct vk_object_base *log_obj,
                               enum nvkmd_va_flags flags,
                               uint8_t pte_kind,
                               uint64_t size_B,
                               uint64_t align_B,
                               uint64_t fixed_addr,
                               struct nvkmd_va **va_out);

VkResult nvkmd_darwin_create_ctx(struct nvkmd_dev *dev,
                                 struct vk_object_base *log_obj,
                                 enum nvkmd_engines engines,
                                 struct nvkmd_ctx **ctx_out);

/* Sync & semaphore slab helpers */
struct vk_device;
struct nvkmd_darwin_dev *nvkmd_darwin_sync_resolve_dev(struct vk_device *vk_dev);
struct vk_sync_type nvkmd_darwin_sync_get_type(void);
bool nvkmd_darwin_dev_alloc_sem_slot(struct nvkmd_darwin_dev *dev, struct nvkmd_darwin_sem_slot *out_slot);
void nvkmd_darwin_release_slot(struct nvkmd_darwin_dev *dev, uint32_t index);

void nvkmd_darwin_release_va(struct nvkmd_darwin_dev *dev, uint32_t handle);
void nvkmd_darwin_dev_mark_lost(struct nvkmd_darwin_dev *dev);
bool nvkmd_darwin_dev_is_lost(struct nvkmd_darwin_dev *dev);

VkResult nvkmd_darwin_sync_cpu_signal(struct nvkmd_darwin_sync *sync, uint64_t value);
VkResult nvkmd_darwin_sync_cpu_wait(struct nvkmd_darwin_dev *dev,
                                    uint32_t wait_count,
                                    const struct vk_sync_wait *waits,
                                    enum vk_sync_wait_flags wait_flags,
                                    uint64_t abs_timeout_ns);
void nvkmd_darwin_sync_mark_submitted(struct nvkmd_darwin_sync *sync, uint64_t signal_value);
void nvkmd_darwin_sync_notify_all(struct nvkmd_darwin_dev *dev);

#ifdef __cplusplus
}
#endif

#endif /* NVKMD_DARWIN_H */
