//
// nv_device_profile.h
// NVDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NV_DEVICE_PROFILE_H
#define NV_DEVICE_PROFILE_H

#include "nv_device_topology.h"
#include "nvair2nir/nvair2nir.h"

static inline uint32_t nv_max_slm_per_lane(uint16_t compute_class) {
    return compute_class >= 0xcdc0u ? 0xffff0u : 0xfffff0u;
}

static inline bool nv_compatible_compute_class(uint16_t selected, uint16_t native) {
    if (selected == native)
        return true;
    // RM may expose an earlier compute class within the same QMD layout.
    if (selected == 0xcdc0u)
        return native == 0xcec0u;
    return (selected == 0xc6c0u || selected == 0xc7c0u) && selected < native && native <= 0xc9c0u;
}

static inline bool nv_build_device_info(const NVAirDeviceDesc *desc, struct nv_device_info *dev, uint8_t *matrix_k) {
    const NVGpuProfile *profile = nv_gpu_profile(desc->sm);
    if (!profile)
        return false;
    const uint16_t chip = desc->chipset ? desc->chipset : profile->chipset;
    const NVGpuProfile *physical = nv_gpu_profile_for_chipset(chip);
    if (!physical || physical->sm != profile->sm)
        return false;

    memset(dev, 0, sizeof(*dev));
    dev->type = NV_DEVICE_TYPE_DIS;
    dev->chipset = chip;
    nv_set_sm_topology(dev, profile);
    dev->tpc_count = desc->tpc_count ? desc->tpc_count : profile->limits.default_tpcs;
    dev->vram_size_B = desc->vram_bytes;
    dev->cls_eng2d = 0x902du;
    dev->cls_m2mf = 0x9039u;
    dev->cls_gpfifo = desc->cls_gpfifo ? desc->cls_gpfifo : profile->classes.gpfifo;
    dev->cls_copy = desc->cls_copy ? desc->cls_copy : profile->classes.copy;
    dev->cls_eng3d = desc->cls_eng3d ? desc->cls_eng3d : profile->classes.eng3d;
    dev->cls_compute = desc->cls_compute ? desc->cls_compute : profile->classes.compute;
    if (dev->cls_eng3d < 0xc597u ||
        dev->cls_eng3d > profile->classes.eng3d ||
        !nv_compatible_compute_class(dev->cls_compute, profile->classes.compute))
        return false;

    *matrix_k = desc->disable_tensor_cores ? 0 : nv_gpu_matrix_k(profile, chip);
    return true;
}

#endif
