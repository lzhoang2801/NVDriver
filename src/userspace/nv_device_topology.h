//
// nv_device_topology.h
// NVDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NV_DEVICE_TOPOLOGY_H
#define NV_DEVICE_TOPOLOGY_H

#include "../NVGpuCapabilities.h"
#include "nouveau/headers/nv_device_info.h"
#include <string.h>

static inline void nv_set_sm_topology(struct nv_device_info *dev, const NVGpuProfile *profile) {
    dev->sm = profile->sm;
    dev->mp_per_tpc = 2;
    dev->max_warps_per_mp = profile->limits.warps;
    dev->max_blocks_per_mp = profile->limits.blocks;
    static const uint16_t turing[] = {32, 64};
    static const uint16_t ampere[] = {0, 8, 16, 32, 64, 100, 132, 164, 196, 228};
    dev->sm_smem_size_count = profile->limits.shared_configs;
    dev->max_smem_per_wg_kB = profile->limits.shared_kib;
    memcpy(dev->sm_smem_sizes_kB, dev->sm == 75u ? turing : ampere, dev->sm_smem_size_count * sizeof(uint16_t));
}

#endif
