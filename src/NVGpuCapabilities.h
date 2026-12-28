//
// NVGpuCapabilities.h
// NVDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NV_GPU_CAPABILITIES_H
#define NV_GPU_CAPABILITIES_H

#include <stdint.h>

enum { NV_VRAM_SUBALLOC_MAX_BYTES = 512U << 10 };

// Fragment banks 0 through 7 belong to the shader root and promoted uniform buffers.
enum { NV_FRAGMENT_INTERLOCK_CBUF_INDEX = 8 };

typedef struct NVGpuProfile {
    uint8_t sm;
    uint16_t chipset;
    const char *family;
    struct {
        uint16_t gpfifo, usermode, eng3d, compute, copy, display;
    } classes;
    struct {
        uint8_t warps, blocks, shared_configs, shared_kib, metal_shared_kib, default_tpcs, matrix_k;
    } limits;
} NVGpuProfile;

static inline const NVGpuProfile *nv_gpu_profile(uint8_t sm) {
    // Class and topology defaults are used only where RM has not supplied the corresponding value.
    static const NVGpuProfile profiles[] = {
        {75, 0x162, "Turing", {0xc46f, 0xc461, 0xc597, 0xc5c0, 0xc5b5, 0xc570}, {32, 16, 2, 64, 48, 36, 8}},
        {80, 0x170, "Ampere", {0xc56f, 0xc561, 0xc697, 0xc6c0, 0xc6b5, 0xc670}, {64, 32, 8, 164, 64, 64, 16}},
        {86, 0x172, "Ampere", {0xc56f, 0xc561, 0xc797, 0xc7c0, 0xc7b5, 0xc670}, {48, 16, 6, 100, 64, 42, 16}},
        {89, 0x192, "Ada Lovelace", {0xc56f, 0xc561, 0xc997, 0xc9c0, 0xc7b5, 0xc770}, {48, 24, 6, 100, 64, 72, 16}},
        {100, 0x1a0, "Blackwell", {0xc96f, 0xc661, 0xcd97, 0xcdc0, 0xc9b5, 0xcb70}, {64, 32, 10, 228, 64, 128, 16}},
        {120, 0x1b2, "Blackwell", {0xca6f, 0xc761, 0xce97, 0xcec0, 0xcab5, 0xcb70}, {48, 24, 6, 99, 64, 96, 16}},
    };
    for (unsigned i = 0; i < sizeof(profiles) / sizeof(profiles[0]); ++i) {
        if (profiles[i].sm == sm)
            return &profiles[i];
    }
    return 0;
}

static inline const NVGpuProfile *nv_gpu_profile_for_chipset(uint16_t chipset) {
    switch (chipset >> 4) {
    case 0x16:
        return nv_gpu_profile(75);
    case 0x17:
        return nv_gpu_profile(chipset == 0x170 ? 80 : 86);
    case 0x19:
        return nv_gpu_profile(89);
    case 0x1a:
        return nv_gpu_profile(100);
    case 0x1b:
        return nv_gpu_profile(120);
    default:
        return 0;
    }
}

static inline uint8_t nv_gpu_matrix_k(const NVGpuProfile *profile, uint16_t chipset) {
    // TU11x shares SM75 with TU10x but has no matrix execution units.
    if (!profile || chipset == 0x167 || chipset == 0x168)
        return 0;
    return profile->limits.matrix_k;
}

#endif
