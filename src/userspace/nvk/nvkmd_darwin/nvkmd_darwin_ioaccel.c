//
// nvkmd_darwin_ioaccel.c
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvkmd_darwin_ioaccel.h"

#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <pthread.h>
#include <string.h>

static IOAccelFns g_ioa;
static pthread_once_t g_ioa_once = PTHREAD_ONCE_INIT;

static void load_ioaccel_once(void) {
    void *h = dlopen("/System/Library/PrivateFrameworks/IOAccelerator.framework/IOAccelerator", RTLD_NOW | RTLD_LOCAL);
    if (!h)
        return;

#define LOAD_SYM(field, name) g_ioa.field = dlsym(h, name)

    LOAD_SYM(device_create_with_api, "IOAccelDeviceCreateWithAPIProperty");
    LOAD_SYM(device_release, "IOAccelDeviceRelease");
    LOAD_SYM(shared_create, "IOAccelSharedCreate");
    LOAD_SYM(shared_release, "IOAccelSharedRelease");
    LOAD_SYM(shared_get_connect, "IOAccelSharedGetConnect");
    LOAD_SYM(shared_create_device_shmem, "IOAccelSharedCreateDeviceShmem");
    LOAD_SYM(resource_create, "IOAccelResourceCreate");
    LOAD_SYM(resource_release, "IOAccelResourceRelease");
    LOAD_SYM(resource_get_data_bytes, "IOAccelResourceGetDataBytes");
    LOAD_SYM(resource_get_client_shared, "IOAccelResourceGetClientShared");
    LOAD_SYM(resource_get_info, "IOAccelResourceGetInfo");
    LOAD_SYM(queue_create_with_qos, "IOAccelCommandQueueCreateWithQoS");
    LOAD_SYM(queue_release, "IOAccelCommandQueueRelease");
    LOAD_SYM(queue_set_dispatch_queue, "IOAccelCommandQueueSetDispatchQueue");
    LOAD_SYM(queue_submit_command_buffers, "IOAccelCommandQueueSubmitCommandBuffers");

#undef LOAD_SYM

    g_ioa.available = g_ioa.device_create_with_api &&
                      g_ioa.device_release &&
                      g_ioa.shared_create &&
                      g_ioa.shared_release &&
                      g_ioa.shared_get_connect &&
                      g_ioa.shared_create_device_shmem &&
                      g_ioa.resource_create &&
                      g_ioa.resource_release &&
                      g_ioa.resource_get_data_bytes &&
                      g_ioa.resource_get_client_shared &&
                      g_ioa.resource_get_info &&
                      g_ioa.queue_create_with_qos &&
                      g_ioa.queue_release &&
                      g_ioa.queue_set_dispatch_queue &&
                      g_ioa.queue_submit_command_buffers;
}

const IOAccelFns *nvkmd_darwin_ioaccel_fns(void) {
    pthread_once(&g_ioa_once, load_ioaccel_once);
    return &g_ioa;
}

uint32_t nvkmd_darwin_resource_get_id(IOAccelResourceRef res) {
    const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();
    if (!res || !ioa->available)
        return 0;

    void *rw = NULL;
    const uint32_t *ro = (const uint32_t *)ioa->resource_get_client_shared(res, &rw);
    if (!ro)
        return 0;

    /* IOAccelClientSharedRO layout: 32 x IOAccelEventEntry (0x100 bytes), then uint32_t resourceID. */
    return ro[0x100 / sizeof(uint32_t)];
}

IOReturn nvkmd_darwin_kabi_get_device_info(io_connect_t shared_conn, NVKernelDeviceInfoOut *out_info) {
    if (!shared_conn || !out_info)
        return kIOReturnBadArgument;
    size_t out_sz = sizeof(*out_info);
    IOReturn kr = IOConnectCallStructMethod(shared_conn, kNVSharedSelGetDeviceInfo, NULL, 0, out_info, &out_sz);
    return kr == kIOReturnSuccess && out_sz != sizeof(*out_info) ? kIOReturnBadArgument : kr;
}

IOReturn nvkmd_darwin_kabi_va_reserve(io_connect_t shared_conn,
                                      const NVKernelVaReserveIn *in_req,
                                      NVKernelVaReserveOut *out_resp) {
    if (!shared_conn || !in_req || !out_resp)
        return kIOReturnBadArgument;
    size_t out_sz = sizeof(*out_resp);
    IOReturn kr =
        IOConnectCallStructMethod(shared_conn, kNVSharedSelVaReserve, in_req, sizeof(*in_req), out_resp, &out_sz);
    return kr == kIOReturnSuccess && out_sz != sizeof(*out_resp) ? kIOReturnBadArgument : kr;
}

IOReturn nvkmd_darwin_kabi_va_free(io_connect_t shared_conn, uint32_t va_handle_id) {
    if (!shared_conn || va_handle_id == 0)
        return kIOReturnBadArgument;
    NVKernelVaFreeIn in = {.vaHandleId = va_handle_id, .reserved = 0};
    return IOConnectCallStructMethod(shared_conn, kNVSharedSelVaFree, &in, sizeof(in), NULL, NULL);
}

IOReturn nvkmd_darwin_kabi_va_bind(io_connect_t shared_conn, const NVKernelVaBindIn *in_req) {
    if (!shared_conn || !in_req)
        return kIOReturnBadArgument;
    return IOConnectCallStructMethod(shared_conn, kNVSharedSelVaBind, in_req, sizeof(*in_req), NULL, NULL);
}

IOReturn nvkmd_darwin_kabi_va_unbind(io_connect_t shared_conn, const NVKernelVaUnbindIn *in_req) {
    if (!shared_conn || !in_req)
        return kIOReturnBadArgument;
    return IOConnectCallStructMethod(shared_conn, kNVSharedSelVaUnbind, in_req, sizeof(*in_req), NULL, NULL);
}

IOReturn nvkmd_darwin_kabi_read_ptimer(io_connect_t shared_conn, uint64_t *out_gpu_ns) {
    if (!shared_conn || !out_gpu_ns)
        return kIOReturnBadArgument;
    NVKernelReadPtimerOut out = {0};
    size_t out_sz = sizeof(out);
    IOReturn kr = IOConnectCallStructMethod(shared_conn, kNVSharedSelReadPtimer, NULL, 0, &out, &out_sz);
    if (kr == kIOReturnSuccess) {
        if (out_sz != sizeof(out))
            return kIOReturnBadArgument;
        *out_gpu_ns = out.gpuTimeNs;
    }
    return kr;
}

io_service_t nvkmd_darwin_find_accelerator_service(uint32_t gpu_index, uint64_t *out_registry_id) {
    io_iterator_t iter = IO_OBJECT_NULL;
    CFMutableDictionaryRef match = IOServiceMatching("NVAccelerator");
    if (!match)
        return IO_OBJECT_NULL;

    if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) != KERN_SUCCESS)
        return IO_OBJECT_NULL;

    io_service_t found = IO_OBJECT_NULL;
    uint32_t idx = 0;
    io_service_t svc;
    while ((svc = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
        if (idx == gpu_index) {
            found = svc;
            if (out_registry_id)
                IORegistryEntryGetRegistryEntryID(found, out_registry_id);
            break;
        }
        IOObjectRelease(svc);
        idx++;
    }
    IOObjectRelease(iter);
    return found;
}

uint64_t nvkmd_darwin_query_vram_used_bytes(io_service_t service) {
    if (!service)
        return 0;

    CFTypeRef prop = IORegistryEntryCreateCFProperty(service, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
    if (!prop)
        return 0;

    uint64_t used = 0;
    if (CFGetTypeID(prop) == CFDictionaryGetTypeID()) {
        CFDictionaryRef dict = (CFDictionaryRef)prop;
        CFNumberRef num = (CFNumberRef)CFDictionaryGetValue(dict, CFSTR("vramUsedBytes"));
        if (num && CFGetTypeID(num) == CFNumberGetTypeID()) {
            int64_t val = 0;
            if (CFNumberGetValue(num, kCFNumberSInt64Type, &val) && val > 0)
                used = (uint64_t)val;
        }
    }
    CFRelease(prop);
    return used;
}

uint32_t nvkmd_darwin_query_abi_version(io_service_t service) {
    if (!service)
        return 0;

    CFTypeRef prop =
        IORegistryEntryCreateCFProperty(service, CFSTR("NVKernelDarwinABIVersion"), kCFAllocatorDefault, 0);
    if (!prop)
        return 0;

    uint32_t ver = 0;
    if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
        int64_t val = 0;
        if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt64Type, &val) && val > 0)
            ver = (uint32_t)val;
    }
    CFRelease(prop);
    return ver;
}
