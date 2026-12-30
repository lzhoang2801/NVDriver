//
// nvkmd_darwin_ctx.c
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvkmd_darwin.h"
#include "nv_push.h"
#include "nv_push_clc86f.h"

#include <Block.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void emit_semaphore(struct nv_push *push,
                           struct nvkmd_darwin_cmd_slot *slot,
                           struct nvkmd_darwin_sync *sync,
                           uint64_t value,
                           bool acquire) {
    const uint32_t index = sync->slot.slot_index;
    __atomic_add_fetch(&sync->dev->sem_refs[index], 1U, __ATOMIC_RELAXED);
    slot->sem_slots[slot->sem_count++] = index;
    P_MTHD(push, NVC86F, SEM_ADDR_LO);
    P_NVC86F_SEM_ADDR_LO(push, (uint32_t)sync->slot.gpu_va >> 2);
    P_NVC86F_SEM_ADDR_HI(push, (uint32_t)(sync->slot.gpu_va >> 32));
    P_NVC86F_SEM_PAYLOAD_LO(push, (uint32_t)value);
    P_NVC86F_SEM_PAYLOAD_HI(push, (uint32_t)(value >> 32));
    P_NVC86F_SEM_EXECUTE(push,
                         {
                             .operation = acquire ? OPERATION_ACQ_STRICT_GEQ : OPERATION_RELEASE,
                             .acquire_switch_tsg = acquire ? ACQUIRE_SWITCH_TSG_EN : ACQUIRE_SWITCH_TSG_DIS,
                             .payload_size = PAYLOAD_SIZE_64BIT,
                         });
}

static void emit_host_mem_op(struct nv_push *push, uint32_t operation) {
    P_MTHD(push, NVC86F, MEM_OP_A);
    P_NVC86F_MEM_OP_A(push, {});
    P_NVC86F_MEM_OP_B(push, 0U);
    P_NVC86F_MEM_OP_C(push, {.membar_type = 0U});
    P_NVC86F_MEM_OP_D(push, {.operation = operation});
}

static void (^const g_noop_scheduled_block)(uint64_t, uint64_t, uint32_t) = ^(uint64_t start,
                                                                              uint64_t end,
                                                                              uint32_t status) {
    (void)start;
    (void)end;
    (void)status;
};

static VkResult exec_ctx_wait_slot_free(struct nvkmd_darwin_exec_ctx *ctx, struct nvkmd_darwin_cmd_slot *slot) {
    struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(ctx->base.dev);
    pthread_mutex_lock(&ctx->comp_mutex);
    while (slot->in_flight && !nvkmd_darwin_dev_is_lost(dev)) {
        const struct timespec timeout = {.tv_nsec = 2000000};
        pthread_cond_timedwait_relative_np(&ctx->comp_cond, &ctx->comp_mutex, &timeout);
    }
    pthread_mutex_unlock(&ctx->comp_mutex);
    return nvkmd_darwin_dev_is_lost(dev) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

static void release_payloads(struct nvkmd_darwin_dev *dev, struct nvkmd_darwin_cmd_slot *slot) {
    for (uint32_t i = 0; i < slot->sem_count; ++i)
        nvkmd_darwin_release_slot(dev, slot->sem_slots[i]);
    slot->sem_count = 0;
}

static void complete_slot(struct nvkmd_darwin_exec_ctx *ctx, struct nvkmd_darwin_cmd_slot *slot, uint32_t status) {
    struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(ctx->base.dev);
    if (status)
        nvkmd_darwin_dev_mark_lost(dev);
    else
        nvkmd_darwin_sync_notify_all(dev);
    pthread_mutex_lock(&ctx->comp_mutex);
    release_payloads(dev, slot);
    slot->in_flight = false;
    pthread_cond_broadcast(&ctx->comp_cond);
    pthread_mutex_unlock(&ctx->comp_mutex);
}

static VkResult exec_ctx_submit_immediate(struct nvkmd_darwin_exec_ctx *ctx,
                                          uint32_t wait_count,
                                          const struct vk_sync_wait *waits,
                                          uint32_t exec_count,
                                          const struct nvkmd_ctx_exec *execs,
                                          uint32_t signal_count,
                                          const struct vk_sync_signal *signals) {
    struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(ctx->base.dev);
    const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

    const uint32_t slot_idx = ctx->ring_cursor % NVKMD_DARWIN_CMD_RING_SIZE;
    struct nvkmd_darwin_cmd_slot *slot = &ctx->ring[slot_idx];
    ctx->ring_cursor++;

    VkResult vr = exec_ctx_wait_slot_free(ctx, slot);
    if (vr != VK_SUCCESS) {
        return vr;
    }

    const uint32_t slice_dw = (NVKMD_DARWIN_CTRL_PB_BYTES / NVKMD_DARWIN_CMD_RING_SIZE) / sizeof(uint32_t);
    const uint32_t slice_base_dw = slot_idx * slice_dw;
    const uint64_t acq_va = ctx->ctrl_pb->va->addr + (uint64_t)slice_base_dw * sizeof(uint32_t);
    _Static_assert(NVKMD_DARWIN_CTRL_PB_BYTES / NVKMD_DARWIN_CMD_RING_SIZE / sizeof(uint32_t) >=
                       12 * NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT + 11,
                   "Acquire and release methods must fit one slice");
    struct nv_push push;
    nv_push_init(&push, (uint32_t *)ctx->ctrl_pb->map + slice_base_dw, slice_dw, SUBC_MASK_ALL);
    pthread_mutex_lock(&dev->sync_mutex);
    for (uint32_t i = 0; i < wait_count; i++) {
        struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(waits[i].sync);
        uint64_t value = s->base.flags & VK_SYNC_IS_TIMELINE ? waits[i].wait_value : s->submitted_value;
        if (value)
            emit_semaphore(&push, slot, s, value, true);
    }
    const uint32_t acq_dw = nv_push_dw_count(&push);
    const uint64_t sig_va = acq_va + acq_dw * sizeof(uint32_t);
    if (signal_count) {
        // Make earlier GPU writes visible before the host can observe a completed payload.
        P_IMMD_WORD(&push, NVC86F, WFI, SCOPE_ALL);
        emit_host_mem_op(&push, NVC86F_MEM_OP_D_OPERATION_L2_FLUSH_DIRTY);
        emit_host_mem_op(&push, NVC86F_MEM_OP_D_OPERATION_MEMBAR);
        for (uint32_t i = 0; i < signal_count; i++) {
            struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(signals[i].sync);
            uint64_t value = s->base.flags & VK_SYNC_IS_TIMELINE ? signals[i].signal_value : s->submitted_value + 1;
            emit_semaphore(&push, slot, s, value, false);
        }
    }
    const uint32_t sig_dw = nv_push_dw_count(&push) - acq_dw;
    pthread_mutex_unlock(&dev->sync_mutex);

    const uint32_t total_entries = (acq_dw ? 1U : 0U) + exec_count + (sig_dw ? 1U : 0U);
    if (!total_entries)
        return VK_SUCCESS;

    // Publish the control pushbuffer before ringing the doorbell.
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_sfence();
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif

    const size_t pkt_bytes = sizeof(NVKernelCmdGpfifoSubmitHeader) + (size_t)total_entries * sizeof(NVGpfifoWireEntry);
    if (pkt_bytes > slot->cmd_size) {
        complete_slot(ctx, slot, kIOReturnNoSpace);
        return VK_ERROR_DEVICE_LOST;
    }

    NVKernelCmdGpfifoSubmitHeader *hdr = (NVKernelCmdGpfifoSubmitHeader *)slot->cmd_addr;
    hdr->type = kNVKernelCmdGpfifoSubmit;
    hdr->size = (uint32_t)pkt_bytes;
    hdr->entryCount = total_entries;
    hdr->flags = kNVSubmitFlagExplicitCoherency |
                 kNVSubmitFlagNeedSysmemRead |
                 (sig_dw == 0 ? kNVSubmitFlagNeedSysmemWrite : 0U) |
                 kNVSubmitFlagNvk |
                 ctx->submit_engine_flags;

    NVGpfifoWireEntry *wire = (NVGpfifoWireEntry *)(hdr + 1);
    uint32_t wi = 0;
    if (acq_dw > 0) {
        wire[wi].gpu_va = acq_va;
        wire[wi].dword_count = acq_dw;
        wire[wi].flags = kNVGpfifoSync;
        wi++;
    }
    for (uint32_t i = 0; i < exec_count; i++) {
        uint32_t eflags = 0;
        /* Wait for kernel prologue's L2 sysmem-invalidate (or acq_pb) before PBDMA prefetches
         * the first user pushbuffer entry whenever sysmem read or semaphore wait is active. */
        if (i == 0 || execs[i].no_prefetch)
            eflags |= kNVGpfifoSync;
        if (execs[i].incomplete)
            eflags |= kNVGpfifoIncomplete;
        wire[wi].gpu_va = execs[i].addr;
        wire[wi].dword_count = execs[i].size_B / 4U;
        wire[wi].flags = eflags;
        wi++;
    }
    if (sig_dw > 0) {
        wire[wi].gpu_va = sig_va;
        wire[wi].dword_count = sig_dw;
        wire[wi].flags = 0;
        wi++;
    }

    const uint32_t seg_total_len = (uint32_t)(sizeof(IOAccelSegmentListHeaderDarwin) +
                                              sizeof(IOAccelSegmentResourceListHeaderDarwin) +
                                              sizeof(IOAccelResourceGroupDarwin));
    memset(slot->seg_addr, 0, seg_total_len);
    IOAccelSegmentListHeaderDarwin *slh = (IOAccelSegmentListHeaderDarwin *)slot->seg_addr;
    slh->kernel_cmd_shmem_id = slot->cmd_id;
    slh->flags = 0;
    slh->segment_count = 1;
    slh->length = seg_total_len | 0x80000000U;

    IOAccelSegmentResourceListHeaderDarwin *srl = (IOAccelSegmentResourceListHeaderDarwin *)(slh + 1);
    srl->trace_id = 0;
    srl->kcmd_start_off = 0;
    srl->kcmd_end_off = (uint32_t)pkt_bytes;
    srl->total_resources = 1;
    srl->group_count = 1;

    IOAccelResourceGroupDarwin *grp = (IOAccelResourceGroupDarwin *)(srl + 1);
    grp->res_id[0] = nvkmd_darwin_mem(ctx->ctrl_pb)->resource_id;
    grp->flags[0] = 0x01; /* read */
    grp->next_group = 0xFFFFU;
    grp->count = 1;

    pthread_mutex_lock(&ctx->comp_mutex);
    slot->in_flight = true;
    pthread_mutex_unlock(&ctx->comp_mutex);

    IOAccelCommandQueueSubmitArgs1Darwin submit_args;
    memset(&submit_args, 0, sizeof(submit_args));
    submit_args.count = 1;
    submit_args.entry.cmd_shmem_id = slot->cmd_id;
    submit_args.entry.seg_shmem_id = slot->seg_id;
    submit_args.entry.scheduled_block = Block_copy(g_noop_scheduled_block);
    submit_args.entry.completed_block = Block_copy(slot->comp_block);

    IOReturn kr = ioa->queue_submit_command_buffers(ctx->queue, &submit_args);
    if (kr != kIOReturnSuccess) {
        Block_release(submit_args.entry.scheduled_block);
        Block_release(submit_args.entry.completed_block);
        complete_slot(ctx, slot, kr);
        return VK_ERROR_DEVICE_LOST;
    }
    for (uint32_t i = 0; i < signal_count; ++i)
        nvkmd_darwin_sync_mark_submitted(nvkmd_darwin_sync(signals[i].sync), signals[i].signal_value);
    return VK_SUCCESS;
}

static VkResult nvkmd_darwin_exec_ctx_flush(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj) {
    (void)log_obj;
    struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
    const uint32_t exec_count = ctx->exec_count;

    if (exec_count == 0 && ctx->wait_count == 0 && ctx->signal_count == 0)
        return nvkmd_darwin_dev_is_lost(nvkmd_darwin_dev(_ctx->dev)) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;

    VkResult vr = exec_ctx_submit_immediate(
        ctx, ctx->wait_count, ctx->waits, exec_count, ctx->execs, ctx->signal_count, ctx->signals);
    ctx->exec_count = 0;
    ctx->wait_count = 0;
    ctx->signal_count = 0;
    return vr;
}

static VkResult nvkmd_darwin_exec_ctx_wait(struct nvkmd_ctx *_ctx,
                                           struct vk_object_base *log_obj,
                                           uint32_t wait_count,
                                           const struct vk_sync_wait *waits) {
    struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
    for (uint32_t i = 0; i < wait_count; i++) {
        if (ctx->wait_count >= NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT) {
            VkResult vr = nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
            if (vr != VK_SUCCESS)
                return vr;
        }
        ctx->waits[ctx->wait_count++] = waits[i];
    }
    return VK_SUCCESS;
}

static VkResult nvkmd_darwin_exec_ctx_exec(struct nvkmd_ctx *_ctx,
                                           struct vk_object_base *log_obj,
                                           uint32_t exec_count,
                                           const struct nvkmd_ctx_exec *execs) {
    if (exec_count == 0)
        return VK_SUCCESS;

    struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
    for (uint32_t start = 0; start < exec_count;) {
        uint32_t end = start;
        do {
            if (end == exec_count || end - start == NVKMD_DARWIN_MAX_PUSH_PER_SUBMIT)
                return VK_ERROR_UNKNOWN;
            const struct nvkmd_ctx_exec *entry = &execs[end++];
            if ((entry->addr & 3) || (entry->size_B & 3) || !entry->size_B || entry->size_B >= (1U << 23))
                return VK_ERROR_UNKNOWN;
        } while (execs[end - 1].incomplete);
        // A push chain cannot straddle two IOAccel submissions.
        if (ctx->exec_count + end - start > NVKMD_DARWIN_MAX_PUSH_PER_SUBMIT) {
            VkResult result = nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
            if (result != VK_SUCCESS)
                return result;
        }
        memcpy(ctx->execs + ctx->exec_count, execs + start, (end - start) * sizeof(*execs));
        ctx->exec_count += end - start;
        start = end;
    }
    return VK_SUCCESS;
}

static VkResult nvkmd_darwin_exec_ctx_signal(struct nvkmd_ctx *_ctx,
                                             struct vk_object_base *log_obj,
                                             uint32_t signal_count,
                                             const struct vk_sync_signal *signals) {
    struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
    for (uint32_t i = 0; i < signal_count; i++) {
        if (ctx->signal_count >= NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT) {
            VkResult vr = nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
            if (vr != VK_SUCCESS)
                return vr;
        }
        ctx->signals[ctx->signal_count++] = signals[i];
    }
    return nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
}

static VkResult nvkmd_darwin_exec_ctx_sync(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj) {
    struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
    VkResult vr = nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
    if (vr != VK_SUCCESS)
        return vr;

    for (uint32_t i = 0; i < NVKMD_DARWIN_CMD_RING_SIZE; ++i) {
        vr = exec_ctx_wait_slot_free(ctx, &ctx->ring[i]);
        if (vr != VK_SUCCESS)
            return vr;
    }
    return VK_SUCCESS;
}

static void nvkmd_darwin_exec_ctx_destroy(struct nvkmd_ctx *_ctx) {
    struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
    struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_ctx->dev);
    const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

    for (uint32_t i = 0; i < NVKMD_DARWIN_CMD_RING_SIZE; i++)
        (void)exec_ctx_wait_slot_free(ctx, &ctx->ring[i]);

    if (ctx->queue)
        ioa->queue_release(ctx->queue);
    if (ctx->detach_callbacks) {
        dispatch_sync(dev->completion_dq, ctx->detach_callbacks);
        Block_release(ctx->detach_callbacks);
    }
    for (uint32_t i = 0; i < NVKMD_DARWIN_CMD_RING_SIZE; i++) {
        release_payloads(dev, &ctx->ring[i]);
        if (ctx->ring[i].comp_block)
            Block_release(ctx->ring[i].comp_block);
    }
    if (ctx->ctrl_pb)
        nvkmd_mem_unref(ctx->ctrl_pb);
    pthread_cond_destroy(&ctx->comp_cond);
    pthread_mutex_destroy(&ctx->comp_mutex);
    free(ctx);
}

const struct nvkmd_ctx_ops nvkmd_darwin_exec_ctx_ops = {
    .destroy = nvkmd_darwin_exec_ctx_destroy,
    .wait = nvkmd_darwin_exec_ctx_wait,
    .exec = nvkmd_darwin_exec_ctx_exec,
    .signal = nvkmd_darwin_exec_ctx_signal,
    .flush = nvkmd_darwin_exec_ctx_flush,
    .sync = nvkmd_darwin_exec_ctx_sync,
};

static bool init_completion_blocks(struct nvkmd_darwin_exec_ctx *ctx) {
    // A reset can end the wait before IOAccel delivers its last block on the serial queue.
    __block struct nvkmd_darwin_exec_ctx *owner = ctx;
    ctx->detach_callbacks = Block_copy(^{
        owner = NULL;
    });
    if (!ctx->detach_callbacks)
        return false;
    for (uint32_t i = 0; i < NVKMD_DARWIN_CMD_RING_SIZE; i++) {
        ctx->ring[i].comp_block = Block_copy(^(uint64_t start, uint64_t end, uint32_t status) {
            if (owner)
                complete_slot(owner, &owner->ring[i], status);
        });
        if (!ctx->ring[i].comp_block)
            return false;
    }
    return true;
}

static VkResult nvkmd_darwin_create_exec_ctx(struct nvkmd_darwin_dev *dev,
                                             struct vk_object_base *log_obj,
                                             enum nvkmd_engines engines,
                                             struct nvkmd_ctx **ctx_out) {
    const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();
    if (nvkmd_darwin_dev_is_lost(dev))
        return VK_ERROR_DEVICE_LOST;

    struct nvkmd_darwin_exec_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx)
        return VK_ERROR_OUT_OF_HOST_MEMORY;

    ctx->base.ops = &nvkmd_darwin_exec_ctx_ops;
    ctx->base.dev = &dev->base;
    if (engines == NVKMD_ENGINE_COPY)
        ctx->submit_engine_flags = kNVSubmitFlagAsyncCopy;
    else if (engines == NVKMD_ENGINE_COMPUTE)
        ctx->submit_engine_flags = kNVSubmitFlagComputeOnly;
    else
        ctx->submit_engine_flags = 0;

    pthread_mutex_init(&ctx->comp_mutex, NULL);
    pthread_cond_init(&ctx->comp_cond, NULL);
    VkResult result = nvkmd_dev_alloc_mapped_mem(&dev->base,
                                                 log_obj,
                                                 NVKMD_DARWIN_CTRL_PB_BYTES,
                                                 dev->base.pdev->bind_align_B,
                                                 NVKMD_MEM_GART,
                                                 NVKMD_MEM_MAP_WR,
                                                 &ctx->ctrl_pb);
    if (result != VK_SUCCESS)
        goto fail;

    for (uint32_t i = 0; i < NVKMD_DARWIN_CMD_RING_SIZE; i++) {
        if (ioa->shared_create_device_shmem(dev->accel_shared,
                                            NVKMD_DARWIN_CMD_SHMEM_BYTES,
                                            &ctx->ring[i].cmd_addr,
                                            &ctx->ring[i].cmd_size,
                                            &ctx->ring[i].cmd_id) != kIOReturnSuccess)
            goto fail;
        if (ioa->shared_create_device_shmem(dev->accel_shared,
                                            NVKMD_DARWIN_SEG_SHMEM_BYTES,
                                            &ctx->ring[i].seg_addr,
                                            &ctx->ring[i].seg_size,
                                            &ctx->ring[i].seg_id) != kIOReturnSuccess)
            goto fail;

        if (!ctx->ring[i].seg_addr ||
            !ctx->ring[i].cmd_addr ||
            ctx->ring[i].seg_size < sizeof(IOAccelSegmentListHeaderDarwin) +
                                        sizeof(IOAccelSegmentResourceListHeaderDarwin) +
                                        sizeof(IOAccelResourceGroupDarwin))
            goto fail;
    }

    if (!init_completion_blocks(ctx)) {
        result = VK_ERROR_OUT_OF_HOST_MEMORY;
        goto fail;
    }
    ctx->queue = ioa->queue_create_with_qos(dev->accel_shared, 0);
    if (!ctx->queue)
        goto fail;
    ioa->queue_set_dispatch_queue(ctx->queue, dev->completion_dq);

    *ctx_out = &ctx->base;
    return VK_SUCCESS;

fail:
    nvkmd_darwin_exec_ctx_destroy(&ctx->base);
    return result == VK_SUCCESS ? VK_ERROR_INITIALIZATION_FAILED : result;
}

// Mesa orders bind and exec on the same queue. VM changes require completed GPU dependencies.
static VkResult bind_wait(struct nvkmd_ctx *ctx,
                          struct vk_object_base *log_obj,
                          uint32_t count,
                          const struct vk_sync_wait *waits) {
    return nvkmd_darwin_sync_cpu_wait(nvkmd_darwin_dev(ctx->dev), count, waits, VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
}

static VkResult bind_ranges(struct nvkmd_ctx *ctx,
                            struct vk_object_base *log_obj,
                            uint32_t count,
                            const struct nvkmd_ctx_bind *binds) {
    for (uint32_t i = 0; i < count; ++i) {
        const struct nvkmd_ctx_bind *b = &binds[i];
        VkResult result;
        if (b->op == NVKMD_BIND_OP_BIND)
            result = nvkmd_va_bind_mem(b->va, log_obj, b->va_offset_B, b->mem, b->mem_offset_B, b->range_B);
        else if (b->op == NVKMD_BIND_OP_UNBIND)
            result = nvkmd_va_unbind(b->va, log_obj, b->va_offset_B, b->range_B);
        else
            return VK_ERROR_UNKNOWN;
        if (result != VK_SUCCESS) {
            nvkmd_darwin_dev_mark_lost(nvkmd_darwin_dev(ctx->dev));
            return result;
        }
    }
    return VK_SUCCESS;
}

static VkResult bind_signal(struct nvkmd_ctx *ctx,
                            struct vk_object_base *log_obj,
                            uint32_t count,
                            const struct vk_sync_signal *signals) {
    for (uint32_t i = 0; i < count; ++i) {
        VkResult result = nvkmd_darwin_sync_cpu_signal(nvkmd_darwin_sync(signals[i].sync), signals[i].signal_value);
        if (result != VK_SUCCESS)
            return result;
    }
    return VK_SUCCESS;
}

static VkResult bind_status(struct nvkmd_ctx *ctx, struct vk_object_base *log_obj) {
    return nvkmd_darwin_dev_is_lost(nvkmd_darwin_dev(ctx->dev)) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

static void bind_destroy(struct nvkmd_ctx *ctx) { free(ctx); }

static const struct nvkmd_ctx_ops bind_ops = {
    .destroy = bind_destroy,
    .wait = bind_wait,
    .bind = bind_ranges,
    .signal = bind_signal,
    .flush = bind_status,
    .sync = bind_status,
};

VkResult nvkmd_darwin_create_ctx(struct nvkmd_dev *dev,
                                 struct vk_object_base *log_obj,
                                 enum nvkmd_engines engines,
                                 struct nvkmd_ctx **ctx_out) {
    if (engines == NVKMD_ENGINE_BIND) {
        struct nvkmd_ctx *ctx = calloc(1, sizeof(*ctx));
        if (!ctx)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        ctx->ops = &bind_ops;
        ctx->dev = dev;
        *ctx_out = ctx;
        return VK_SUCCESS;
    }
    if (engines & NVKMD_ENGINE_BIND)
        return VK_ERROR_INITIALIZATION_FAILED;
    return nvkmd_darwin_create_exec_ctx(nvkmd_darwin_dev(dev), log_obj, engines, ctx_out);
}
