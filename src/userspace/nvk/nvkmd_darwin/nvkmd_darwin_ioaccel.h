//
// nvkmd_darwin_ioaccel.h
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVKMD_DARWIN_IOACCEL_H
#define NVKMD_DARWIN_IOACCEL_H 1

#include <dispatch/dispatch.h>
#include <IOKit/IOKitLib.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "NVGeForce/NVKernelDarwinABI.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *IOAccelDeviceRef;
typedef void *IOAccelSharedRef;
typedef void *IOAccelResourceRef;
typedef void *IOAccelCommandQueueRef;

#define NV_IOACCEL_RES_TYPE_SYSMEM 0x00U
#define NV_IOACCEL_RES_TYPE_VIDMEM 0x40U
#define NV_IOACCEL_RES_TYPE_USERPTR 0x80U
#define NV_IOACCEL_CACHE_MODE_WB 0x000U
#define NV_IOACCEL_CACHE_MODE_WC 0x400U
#define NV_IOACCEL_RES_FLAGS_DEFAULT 0x0430U
#define NV_IOACCEL_RES_FLAGS_PRIVATE 0x2000U

/* IOAccelCommandQueue segment & command buffer shmem wire structs */
typedef struct IOAccelSegmentListHeaderDarwin {
    uint32_t kernel_cmd_shmem_id;
    uint32_t flags;
    uint32_t segment_count;
    uint32_t length; /* bit 31 = finalized (0x80000000) */
} IOAccelSegmentListHeaderDarwin;

typedef struct IOAccelSegmentResourceListHeaderDarwin {
    uint64_t trace_id;
    uint32_t kcmd_start_off;
    uint32_t kcmd_end_off;
    uint32_t total_resources;
    uint32_t group_count;
} IOAccelSegmentResourceListHeaderDarwin;

typedef struct IOAccelResourceGroupDarwin {
    uint32_t res_id[6];
    uint32_t pad[12];
    uint16_t flags[6];
    uint16_t next_group;
    uint16_t count;
} IOAccelResourceGroupDarwin;
_Static_assert(sizeof(IOAccelResourceGroupDarwin) == 0x58, "IOAccelResourceGroupDarwin must be 0x58 bytes");

typedef struct IOAccelCommandQueueSubmitEntryDarwin {
    uint32_t cmd_shmem_id;
    uint32_t seg_shmem_id;
    void *scheduled_block;
    void *completed_block;
} IOAccelCommandQueueSubmitEntryDarwin;
_Static_assert(sizeof(IOAccelCommandQueueSubmitEntryDarwin) == 0x18, "Submit entry must be 0x18 bytes");

typedef struct IOAccelCommandQueueSubmitArgs1Darwin {
    uint32_t reserved;
    uint32_t count;
    IOAccelCommandQueueSubmitEntryDarwin entry;
} IOAccelCommandQueueSubmitArgs1Darwin;

typedef struct IOAccelFns {
    bool available;

    IOAccelDeviceRef (*device_create_with_api)(io_service_t service, const char *api_prop);
    void (*device_release)(IOAccelDeviceRef dev);

    IOAccelSharedRef (*shared_create)(IOAccelDeviceRef dev);
    void (*shared_release)(IOAccelSharedRef shared);
    io_connect_t (*shared_get_connect)(IOAccelSharedRef shared);
    IOReturn (*shared_create_device_shmem)(
        IOAccelSharedRef shared, uint32_t size, void **out_addr, uint32_t *out_size, uint32_t *out_id);

    IOAccelResourceRef (*resource_create)(IOAccelSharedRef shared, void *args, size_t args_size);
    void (*resource_release)(IOAccelResourceRef res);
    void *(*resource_get_data_bytes)(IOAccelResourceRef res);
    void *(*resource_get_client_shared)(IOAccelResourceRef res, void **out_rw);
    bool (*resource_get_info)(IOAccelResourceRef res, void *out_buf, size_t out_size);

    IOAccelCommandQueueRef (*queue_create_with_qos)(IOAccelSharedRef shared, uint32_t qos);
    void (*queue_release)(IOAccelCommandQueueRef queue);
    void (*queue_set_dispatch_queue)(IOAccelCommandQueueRef queue, dispatch_queue_t dq);
    IOReturn (*queue_submit_command_buffers)(IOAccelCommandQueueRef queue, const void *args);
} IOAccelFns;

const IOAccelFns *nvkmd_darwin_ioaccel_fns(void);
uint32_t nvkmd_darwin_resource_get_id(IOAccelResourceRef res);

/* NVSharedUserClient vendor-private selector helpers */
IOReturn nvkmd_darwin_kabi_get_device_info(io_connect_t shared_conn, NVKernelDeviceInfoOut *out_info);
IOReturn nvkmd_darwin_kabi_va_reserve(io_connect_t shared_conn,
                                      const NVKernelVaReserveIn *in_req,
                                      NVKernelVaReserveOut *out_resp);
IOReturn nvkmd_darwin_kabi_va_free(io_connect_t shared_conn, uint32_t va_handle_id);
IOReturn nvkmd_darwin_kabi_va_bind(io_connect_t shared_conn, const NVKernelVaBindIn *in_req);
IOReturn nvkmd_darwin_kabi_va_unbind(io_connect_t shared_conn, const NVKernelVaUnbindIn *in_req);
IOReturn nvkmd_darwin_kabi_read_ptimer(io_connect_t shared_conn, uint64_t *out_gpu_ns);

/* Service enumeration helper */
io_service_t nvkmd_darwin_find_accelerator_service(uint32_t gpu_index, uint64_t *out_registry_id);
uint64_t nvkmd_darwin_query_vram_used_bytes(io_service_t service);
uint32_t nvkmd_darwin_query_abi_version(io_service_t service);

#ifdef __cplusplus
}
#endif

#endif /* NVKMD_DARWIN_IOACCEL_H */
