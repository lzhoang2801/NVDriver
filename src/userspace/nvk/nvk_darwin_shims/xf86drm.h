//
// xf86drm.h
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

/* SPDX-License-Identifier: MIT */
/* Minimal Darwin libdrm device-enumeration shim for unmodified Mesa vk_instance.c. */
#ifndef NVK_DARWIN_XF86DRM_H
#define NVK_DARWIN_XF86DRM_H

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DRM_NODE_PRIMARY 0
#define DRM_NODE_CONTROL 1
#define DRM_NODE_RENDER 2
#define DRM_NODE_MAX 3

#define DRM_BUS_PCI 0
#define DRM_BUS_USB 1
#define DRM_BUS_PLATFORM 2
#define DRM_BUS_HOST1X 3

typedef unsigned int drm_magic_t;

typedef struct _drmPciDeviceInfo {
    uint16_t vendor_id;
    uint16_t device_id;
    uint16_t subvendor_id;
    uint16_t subdevice_id;
    uint8_t revision_id;
} drmPciDeviceInfo, *drmPciDeviceInfoPtr;

typedef struct _drmPciBusInfo {
    uint16_t domain;
    uint8_t bus;
    uint8_t dev;
    uint8_t func;
} drmPciBusInfo, *drmPciBusInfoPtr;

typedef struct _drmDevice {
    char **nodes;
    int available_nodes;
    int bustype;
    union {
        drmPciBusInfoPtr pci;
    } businfo;
    union {
        drmPciDeviceInfoPtr pci;
    } deviceinfo;
    uint32_t darwin_gpu_index;
} drmDevice, *drmDevicePtr;

int drmGetDevices2(uint32_t flags, drmDevicePtr devices[], int max_devices);
void drmFreeDevices(drmDevicePtr devices[], int count);

static inline int drmGetMagic(int fd, drm_magic_t *magic) {
    (void)fd;
    (void)magic;
    return -EINVAL;
}
static inline int drmGetDevice2(int fd, uint32_t flags, drmDevicePtr *device) {
    (void)fd;
    (void)flags;
    (void)device;
    return -ENOENT;
}
static inline int drmGetDeviceFromDevId(dev_t dev_id, uint32_t flags, drmDevicePtr *device) {
    (void)dev_id;
    (void)flags;
    (void)device;
    return -ENOENT;
}
static inline void drmFreeDevice(drmDevicePtr *device) { (void)device; }
static inline char *drmGetDeviceNameFromFd2(int fd) {
    (void)fd;
    return NULL;
}
static inline int drmGetNodeTypeFromFd(int fd) {
    (void)fd;
    return -1;
}
static inline char *drmGetRenderDeviceNameFromFd(int fd) {
    (void)fd;
    return NULL;
}

#ifdef __cplusplus
}
#endif

#endif /* NVK_DARWIN_XF86DRM_H */
