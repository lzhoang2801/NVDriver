//
// nvair_cache.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvair_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#endif

#if defined(_WIN32)
#include <direct.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nvair {

static constexpr uint32_t kCacheMagic = 0x4E565343u;
static constexpr uint32_t kCacheFormatVersion = 47u;
static constexpr uint32_t kDiskCacheVersion = 119u;

#ifdef __APPLE__
using Sha256Ctx = CC_SHA256_CTX;

static void sha256_init(Sha256Ctx &ctx) { CC_SHA256_Init(&ctx); }

static void sha256_update(Sha256Ctx &ctx, const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    while (len) {
        const auto chunk = static_cast<CC_LONG>(std::min<size_t>(len, UINT32_MAX));
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        len -= chunk;
    }
}

static void sha256_final(Sha256Ctx &ctx, uint8_t out[32]) { CC_SHA256_Final(out, &ctx); }
#else
struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t buffer[64];
};

static constexpr uint32_t kSha256K[64] {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_init(Sha256Ctx &ctx) {
    ctx.state[0] = 0x6a09e667u;
    ctx.state[1] = 0xbb67ae85u;
    ctx.state[2] = 0x3c6ef372u;
    ctx.state[3] = 0xa54ff53au;
    ctx.state[4] = 0x510e527fu;
    ctx.state[5] = 0x9b05688cu;
    ctx.state[6] = 0x1f83d9abu;
    ctx.state[7] = 0x5be0cd19u;
    ctx.bitcount = 0;
}

static void sha256_transform(Sha256Ctx &ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx.state[0];
    uint32_t b = ctx.state[1];
    uint32_t c = ctx.state[2];
    uint32_t d = ctx.state[3];
    uint32_t e = ctx.state[4];
    uint32_t f = ctx.state[5];
    uint32_t g = ctx.state[6];
    uint32_t h = ctx.state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    ctx.state[0] += a;
    ctx.state[1] += b;
    ctx.state[2] += c;
    ctx.state[3] += d;
    ctx.state[4] += e;
    ctx.state[5] += f;
    ctx.state[6] += g;
    ctx.state[7] += h;
}

static void sha256_update(Sha256Ctx &ctx, const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    size_t idx = static_cast<size_t>((ctx.bitcount >> 3) & 63u);
    ctx.bitcount += static_cast<uint64_t>(len) << 3;

    if (idx > 0 && idx + len >= 64) {
        const size_t fill = 64 - idx;
        std::memcpy(ctx.buffer + idx, p, fill);
        sha256_transform(ctx, ctx.buffer);
        p += fill;
        len -= fill;
        idx = 0;
    }
    while (len >= 64) {
        sha256_transform(ctx, p);
        p += 64;
        len -= 64;
    }
    if (len > 0) {
        std::memcpy(ctx.buffer + idx, p, len);
    }
}

static void sha256_final(Sha256Ctx &ctx, uint8_t out[32]) {
    uint8_t pad[64] {};
    pad[0] = 0x80u;
    const uint64_t bits = ctx.bitcount;
    const size_t idx = static_cast<size_t>((bits >> 3) & 63u);
    const size_t pad_len = (idx < 56) ? (56 - idx) : (120 - idx);
    sha256_update(ctx, pad, pad_len);

    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
        len_be[i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xFFu);
    }
    sha256_update(ctx, len_be, 8);

    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((ctx.state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((ctx.state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((ctx.state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(ctx.state[i] & 0xFFu);
    }
}

#endif

static std::string hex_key(const uint8_t key[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[static_cast<size_t>(i * 2 + 0)] = kHex[(key[i] >> 4) & 0xFu];
        s[static_cast<size_t>(i * 2 + 1)] = kHex[key[i] & 0xFu];
    }
    return s;
}

static void make_dir_if_needed(const std::string &path) {
#if defined(_WIN32)
    _mkdir(path.c_str());
#else
    mkdir(path.c_str(), 0755);
#endif
}

struct DiskHeader {
    uint32_t magic;
    uint32_t version;
    uint8_t key[32];
    uint8_t sm;
    uint8_t stage;
    uint8_t num_gprs;
    uint8_t num_control_barriers;
    uint32_t max_warps_per_sm;
    uint32_t num_instrs;
    uint8_t matrix_usage;
    uint8_t prefer_unsplit_single_warp;
    uint64_t num_static_cycles;
    uint32_t slm_size;
    uint32_t crs_size;
    uint32_t smem_size;
    uint16_t smem_scratch_per_thread;
    uint16_t local_size[3];
    uint8_t flags;
    uint8_t mesh_topology;
    uint8_t clip_enable;
    uint8_t cull_enable;
    uint16_t mesh_max_vertices;
    uint16_t mesh_max_primitives;
    uint32_t task_payload_smem_size;
    uint32_t sph[32];
    uint32_t gs_sph[32];
    uint32_t code_size;
    uint32_t rodata_size;
    uint32_t asm_size;
    NVAirReflection reflection;
};

static void pack_disk_header(const uint8_t key[32], const CacheRecord &rec, DiskHeader &hdr) {
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic = kCacheMagic;
    hdr.version = kCacheFormatVersion;
    std::memcpy(hdr.key, key, 32);
    hdr.sm = rec.sm;
    hdr.stage = rec.stage;
    hdr.num_gprs = rec.num_gprs;
    hdr.num_control_barriers = rec.num_control_barriers;
    hdr.max_warps_per_sm = rec.max_warps_per_sm;
    hdr.num_instrs = rec.num_instrs;
    hdr.matrix_usage = rec.matrix_usage;
    hdr.prefer_unsplit_single_warp = rec.prefer_unsplit_single_warp;
    hdr.num_static_cycles = rec.num_static_cycles;
    hdr.slm_size = rec.slm_size;
    hdr.crs_size = rec.crs_size;
    hdr.smem_size = rec.smem_size;
    hdr.smem_scratch_per_thread = rec.smem_scratch_per_thread;
    std::memcpy(hdr.local_size, rec.local_size, sizeof(hdr.local_size));
    hdr.flags = static_cast<uint8_t>((rec.writes_depth ? 1u : 0u) |
                                     (rec.early_fragment_tests ? 2u : 0u) |
                                     (rec.writes_layer ? 4u : 0u) |
                                     (rec.writes_point_size ? 8u : 0u) |
                                     (rec.uses_sample_shading ? 16u : 0u) |
                                     (rec.has_gs_sph ? 32u : 0u) |
                                     (rec.z_min_bounded ? 64u : 0u) |
                                     (rec.z_max_bounded ? 128u : 0u));
    hdr.mesh_topology = rec.mesh_topology;
    hdr.clip_enable = rec.clip_enable;
    hdr.cull_enable = rec.cull_enable;
    hdr.mesh_max_vertices = rec.mesh_max_vertices;
    hdr.mesh_max_primitives = rec.mesh_max_primitives;
    hdr.task_payload_smem_size = rec.task_payload_smem_size;
    std::memcpy(hdr.sph, rec.sph, sizeof(hdr.sph));
    std::memcpy(hdr.gs_sph, rec.gs_sph, sizeof(hdr.gs_sph));
    hdr.code_size = static_cast<uint32_t>(rec.code.size());
    hdr.rodata_size = static_cast<uint32_t>(rec.rodata.size());
    hdr.asm_size = static_cast<uint32_t>(rec.asm_str.size());
    hdr.reflection = rec.reflection;
}

static void unpack_disk_header(const DiskHeader &hdr, CacheRecord &out_rec) {
    out_rec.sm = hdr.sm;
    out_rec.stage = hdr.stage;
    out_rec.num_gprs = hdr.num_gprs;
    out_rec.num_control_barriers = hdr.num_control_barriers;
    out_rec.max_warps_per_sm = hdr.max_warps_per_sm;
    out_rec.num_instrs = hdr.num_instrs;
    out_rec.matrix_usage = hdr.matrix_usage;
    out_rec.num_static_cycles = hdr.num_static_cycles;
    out_rec.slm_size = hdr.slm_size;
    out_rec.crs_size = hdr.crs_size;
    out_rec.smem_size = hdr.smem_size;
    out_rec.smem_scratch_per_thread = hdr.smem_scratch_per_thread;
    std::memcpy(out_rec.local_size, hdr.local_size, sizeof(out_rec.local_size));
    out_rec.writes_depth = (hdr.flags & 1u) != 0u;
    out_rec.early_fragment_tests = (hdr.flags & 2u) != 0u;
    out_rec.writes_layer = (hdr.flags & 4u) != 0u;
    out_rec.writes_point_size = (hdr.flags & 8u) != 0u;
    out_rec.uses_sample_shading = (hdr.flags & 16u) != 0u;
    out_rec.has_gs_sph = (hdr.flags & 32u) != 0u;
    out_rec.z_min_bounded = (hdr.flags & 64u) != 0u;
    out_rec.z_max_bounded = (hdr.flags & 128u) != 0u;
    out_rec.mesh_topology = hdr.mesh_topology;
    out_rec.clip_enable = hdr.clip_enable;
    out_rec.cull_enable = hdr.cull_enable;
    out_rec.mesh_max_vertices = hdr.mesh_max_vertices;
    out_rec.mesh_max_primitives = hdr.mesh_max_primitives;
    out_rec.task_payload_smem_size = hdr.task_payload_smem_size;
    std::memcpy(out_rec.sph, hdr.sph, sizeof(out_rec.sph));
    std::memcpy(out_rec.gs_sph, hdr.gs_sph, sizeof(out_rec.gs_sph));
    out_rec.reflection = hdr.reflection;
    out_rec.prefer_unsplit_single_warp = hdr.prefer_unsplit_single_warp != 0;
}

void populate_cache_record(const NVAirShaderResult &res, CacheRecord &out_rec) {
    out_rec = CacheRecord {};
    out_rec.sm = res.sm;
    out_rec.stage = static_cast<uint8_t>(res.stage);
    out_rec.num_gprs = res.num_gprs;
    out_rec.num_control_barriers = res.num_control_barriers;
    out_rec.max_warps_per_sm = res.max_warps_per_sm;
    out_rec.num_instrs = res.num_instrs;
    out_rec.matrix_usage = res.matrix_usage;
    out_rec.prefer_unsplit_single_warp = res.prefer_unsplit_single_warp;
    out_rec.num_static_cycles = res.num_static_cycles;
    out_rec.slm_size = res.slm_size;
    out_rec.crs_size = res.crs_size;
    out_rec.smem_size = res.smem_size;
    out_rec.smem_scratch_per_thread = res.smem_scratch_per_thread;
    std::memcpy(out_rec.local_size, res.local_size, sizeof(out_rec.local_size));
    out_rec.writes_depth = res.writes_depth;
    out_rec.z_min_bounded = res.z_min_bounded;
    out_rec.z_max_bounded = res.z_max_bounded;
    out_rec.early_fragment_tests = res.early_fragment_tests;
    out_rec.uses_sample_shading = res.uses_sample_shading;
    out_rec.writes_layer = res.writes_layer;
    out_rec.writes_point_size = res.writes_point_size;
    out_rec.clip_enable = res.clip_enable;
    out_rec.cull_enable = res.cull_enable;
    out_rec.has_gs_sph = res.has_gs_sph;
    out_rec.mesh_topology = res.mesh_topology;
    out_rec.mesh_max_vertices = res.mesh_max_vertices;
    out_rec.mesh_max_primitives = res.mesh_max_primitives;
    out_rec.task_payload_smem_size = res.task_payload_smem_size;
    std::memcpy(out_rec.sph, res.sph, sizeof(out_rec.sph));
    std::memcpy(out_rec.gs_sph, res.gs_sph, sizeof(out_rec.gs_sph));
    out_rec.reflection = res.reflection;
    if (res.code && res.code_size > 0u) {
        out_rec.code.assign(res.code, res.code + res.code_size);
    }
    if (res.rodata && res.rodata_size > 0u) {
        out_rec.rodata.assign(res.rodata, res.rodata + res.rodata_size);
    }
    if (res.asm_str && res.asm_str[0]) {
        out_rec.asm_str = res.asm_str;
    }
}

void apply_cache_record(const CacheRecord &rec, NVAirShaderResult &out_res) {
    std::memset(&out_res, 0, sizeof(out_res));
    out_res.status = NVAIR_OK;
    out_res.sm = rec.sm;
    out_res.stage = static_cast<NVAirStage>(rec.stage);
    out_res.num_gprs = rec.num_gprs;
    out_res.num_control_barriers = rec.num_control_barriers;
    out_res.max_warps_per_sm = rec.max_warps_per_sm;
    out_res.num_instrs = rec.num_instrs;
    out_res.matrix_usage = rec.matrix_usage;
    out_res.prefer_unsplit_single_warp = rec.prefer_unsplit_single_warp;
    out_res.num_static_cycles = rec.num_static_cycles;
    out_res.slm_size = rec.slm_size;
    out_res.crs_size = rec.crs_size;
    out_res.smem_size = rec.smem_size;
    out_res.smem_scratch_per_thread = rec.smem_scratch_per_thread;
    std::memcpy(out_res.local_size, rec.local_size, sizeof(out_res.local_size));
    out_res.writes_depth = rec.writes_depth;
    out_res.z_min_bounded = rec.z_min_bounded;
    out_res.z_max_bounded = rec.z_max_bounded;
    out_res.early_fragment_tests = rec.early_fragment_tests;
    out_res.uses_sample_shading = rec.uses_sample_shading;
    out_res.writes_layer = rec.writes_layer;
    out_res.writes_point_size = rec.writes_point_size;
    out_res.clip_enable = rec.clip_enable;
    out_res.cull_enable = rec.cull_enable;
    out_res.has_gs_sph = rec.has_gs_sph;
    out_res.mesh_topology = rec.mesh_topology;
    out_res.mesh_max_vertices = rec.mesh_max_vertices;
    out_res.mesh_max_primitives = rec.mesh_max_primitives;
    out_res.task_payload_smem_size = rec.task_payload_smem_size;
    std::memcpy(out_res.sph, rec.sph, sizeof(out_res.sph));
    std::memcpy(out_res.gs_sph, rec.gs_sph, sizeof(out_res.gs_sph));
    out_res.reflection = rec.reflection;
}

void compute_compile_cache_key(uint8_t sm,
                               uint16_t chipset,
                               const uint8_t *bitcode,
                               size_t bitcode_size,
                               const NVAirCompileOptions *opts,
                               uint8_t out_key[32]) {
    Sha256Ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, &kDiskCacheVersion, sizeof(kDiskCacheVersion));
    sha256_update(ctx, &sm, sizeof(sm));
    sha256_update(ctx, &chipset, sizeof(chipset));
    if (bitcode && bitcode_size > 0) {
        sha256_update(ctx, bitcode, bitcode_size);
    }
    if (opts) {
        if (opts->entry_name) {
            sha256_update(ctx, opts->entry_name, std::strlen(opts->entry_name) + 1);
        }
        sha256_update(ctx, opts->workgroup_size_override, sizeof(opts->workgroup_size_override));
        sha256_update(ctx, &opts->max_total_threads_per_threadgroup, sizeof(opts->max_total_threads_per_threadgroup));
        const uint8_t flags = (opts->force_sample_shading ? 1u : 0u) |
                              (opts->has_object_shader ? 2u : 0u) |
                              (opts->dump_asm ? 4u : 0u) |
                              (opts->disable_tensor_cores ? 8u : 0u) |
                              (opts->disable_hw_cbufs ? 16u : 0u) |
                              (opts->disable_smem_scratch ? 32u : 0u) |
                              (opts->nonuniform_dispatch ? 64u : 0u) |
                              (opts->opencl_mode ? 128u : 0u);
        sha256_update(ctx, &flags, sizeof(flags));
        auto hash_fconsts = [&](const NVAirFunctionConstant *fcs, uint32_t count) {
            if (!fcs || count == 0u) {
                return;
            }
            for (uint32_t fi = 0u; fi < count; ++fi) {
                const NVAirFunctionConstant &fc = fcs[fi];
                const uint32_t sz = std::min<uint32_t>(fc.byte_size, sizeof(fc.data));
                sha256_update(ctx, &fc.is_named, sizeof(fc.is_named));
                if (fc.is_named) {
                    const size_t nlen = strnlen(fc.name, sizeof(fc.name));
                    const uint32_t nlen32 = static_cast<uint32_t>(nlen);
                    sha256_update(ctx, &nlen32, sizeof(nlen32));
                    if (nlen > 0u) {
                        sha256_update(ctx, fc.name, nlen);
                    }
                } else {
                    sha256_update(ctx, &fc.index, sizeof(fc.index));
                }
                sha256_update(ctx, &sz, sizeof(sz));
                if (sz > 0u) {
                    sha256_update(ctx, fc.data, sz);
                }
            }
        };
        sha256_update(ctx, &opts->num_function_constants, sizeof(opts->num_function_constants));
        hash_fconsts(opts->function_constants, opts->num_function_constants);
        sha256_update(ctx, &opts->num_linked_functions, sizeof(opts->num_linked_functions));
        if (opts->linked_functions && opts->num_linked_functions > 0) {
            for (uint32_t i = 0; i < opts->num_linked_functions; ++i) {
                const NVAirLinkedFunction &lf = opts->linked_functions[i];
                if (lf.name) {
                    sha256_update(ctx, lf.name, std::strlen(lf.name) + 1);
                }
                if (lf.entry_name && lf.entry_name[0]) {
                    static const uint8_t kEnTag[2] {'E', 'N'};
                    sha256_update(ctx, kEnTag, sizeof(kEnTag));
                    sha256_update(ctx, lf.entry_name, std::strlen(lf.entry_name) + 1);
                }
                const uint64_t bsz = static_cast<uint64_t>(lf.bitcode_size);
                sha256_update(ctx, &bsz, sizeof(bsz));
                if (lf.bitcode && lf.bitcode_size > 0) {
                    sha256_update(ctx, lf.bitcode, lf.bitcode_size);
                }
                sha256_update(ctx, &lf.function_id, sizeof(lf.function_id));
                sha256_update(ctx, &lf.num_function_constants, sizeof(lf.num_function_constants));
                hash_fconsts(lf.function_constants, lf.num_function_constants);
            }
        }
        sha256_update(ctx, &opts->num_prev_stage_outputs, sizeof(opts->num_prev_stage_outputs));
        if (opts->prev_stage_outputs && opts->num_prev_stage_outputs > 0) {
            for (uint32_t i = 0u; i < opts->num_prev_stage_outputs; ++i) {
                const NVAirStageIO &io = opts->prev_stage_outputs[i];
                sha256_update(ctx, &io.semantic_slot, sizeof(io.semantic_slot));
                sha256_update(ctx, &io.user_location, sizeof(io.user_location));
                sha256_update(ctx, &io.components, sizeof(io.components));
                const uint32_t interp = static_cast<uint32_t>(io.interp);
                const uint8_t io_flags = (io.is_output ? 1u : 0u) | (io.is_per_primitive ? 2u : 0u);
                sha256_update(ctx, &interp, sizeof(interp));
                sha256_update(ctx, &io_flags, sizeof(io_flags));
                const uint32_t nlen = static_cast<uint32_t>(strnlen(io.name, sizeof(io.name)));
                sha256_update(ctx, &nlen, sizeof(nlen));
                if (nlen > 0u) {
                    sha256_update(ctx, io.name, nlen);
                }
                const uint32_t alen = static_cast<uint32_t>(strnlen(io.attr_name, sizeof(io.attr_name)));
                sha256_update(ctx, &alen, sizeof(alen));
                if (alen > 0u) {
                    sha256_update(ctx, io.attr_name, alen);
                }
            }
        }
        sha256_update(ctx, opts->prev_stage_prim_omap, sizeof(opts->prev_stage_prim_omap));
        if (opts->max_buffer_align != 0u) {
            static const uint8_t kMbaTag[4] {'M', 'B', 'A', 0u};
            sha256_update(ctx, kMbaTag, sizeof(kMbaTag));
            sha256_update(ctx, &opts->max_buffer_align, sizeof(opts->max_buffer_align));
        }
        if (opts->disable_unwritten_readonly_opt) {
            static const uint8_t kNroTag[4] {'N', 'R', 'O', 1u};
            sha256_update(ctx, kNroTag, sizeof(kNroTag));
        }
        if (opts->opencl_inline_dispatch) {
            static const uint8_t kCidTag[4] {'C', 'I', 'D', 1u};
            sha256_update(ctx, kCidTag, sizeof(kCidTag));
        }
        if (opts->opencl_write_fmt_bits != 0ull) {
            static const uint8_t kCwfTag[4] {'C', 'W', 'F', 1u};
            sha256_update(ctx, kCwfTag, sizeof(kCwfTag));
            sha256_update(ctx, &opts->opencl_write_fmt_bits, sizeof(opts->opencl_write_fmt_bits));
        }
    }
    if (const char *ie = std::getenv("NVMTL_IF_ELSE_MAX"); ie && *ie) {
        static const uint8_t kIeTag[4] {'I', 'E', 'M', 1u};
        sha256_update(ctx, kIeTag, sizeof(kIeTag));
        sha256_update(ctx, ie, strlen(ie));
    }
    if (const char *clg = std::getenv("NVMTL_CL_TARGET_GPRS"); clg && *clg) {
        static const uint8_t kClgTag[4] {'C', 'L', 'G', 1u};
        sha256_update(ctx, kClgTag, sizeof(kClgTag));
        sha256_update(ctx, clg, strlen(clg));
    }
    if (const char *uro = std::getenv("NVMTL_UNWRITTEN_RO"); uro && *uro) {
        static const uint8_t kUroTag[4] {'U', 'R', 'O', 2u};
        sha256_update(ctx, kUroTag, sizeof(kUroTag));
        sha256_update(ctx, uro, strlen(uro));
    }
    if (const char *smem = std::getenv("NVMTL_MAX_SMEM_SCRATCH"); smem && *smem) {
        static const uint8_t kSmemTag[4] {'S', 'M', 'S', 1u};
        sha256_update(ctx, kSmemTag, sizeof(kSmemTag));
        sha256_update(ctx, smem, strlen(smem));
    }
    if (const char *pie = std::getenv("NVMTL_POST_IF_ELSE"); pie && *pie) {
        static const uint8_t kPieTag[4] {'P', 'I', 'E', 1u};
        sha256_update(ctx, kPieTag, sizeof(kPieTag));
        sha256_update(ctx, pie, strlen(pie));
    }
    if (const char *hcd = std::getenv("NVMTL_HW_CBUF_DEVICE_RO"); hcd && *hcd) {
        static const uint8_t kHcdTag[4] {'H', 'C', 'D', 1u};
        sha256_update(ctx, kHcdTag, sizeof(kHcdTag));
        sha256_update(ctx, hcd, strlen(hcd));
    }
    static constexpr const char *kNakPatchEnvVars[] {
        "NVK_STRONG_GLOBAL_LOADS",
        "NVMTL_NAK_STRONG_STORES",
        "NVMTL_NAK_NO_PREPASS",
        "NVMTL_NAK_PREPASS_PICK",
        "NVMTL_NAK_NOIMMCSE",
        "NVMTL_NAK_NOIMMHOIST",
        "NVMTL_NAK_LOOPCONT",
        "NVMTL_NAK_NO_PIN_WHOLE",
        "NVMTL_NAK_PIN_WHOLE_MIN",
        "NAK_NO_PIN_ADDR",
        "NVMTL_NAK_NO_PEEP",
        "NVMTL_NAK_NO_U2FMAGIC",
        "NAK_NO_OPT_FPOW",
        "NVMTL_NAK_ARR_SCRATCH",
        "NVMTL_NAK_NO_SINKINC",
        "NVMTL_NAK_NO_LDSINK",
        "NVMTL_NAK_NO_PUNROLL",
        "NVMTL_NAK_NO_PUNROLL2",
        "NVMTL_NAK_NO_PREDLOAD",
        "NVMTL_NAK_PREDLOAD_MAX",
        "NAK_NO_LICM",
    };
    for (const char *name : kNakPatchEnvVars) {
        if (const char *val = std::getenv(name); val && *val) {
            static const uint8_t kNakEnvTag[4] {'N', 'E', 'N', 'V'};
            const uint32_t nlen = static_cast<uint32_t>(strlen(name));
            const uint32_t vlen = static_cast<uint32_t>(strlen(val));
            sha256_update(ctx, kNakEnvTag, sizeof(kNakEnvTag));
            sha256_update(ctx, &nlen, sizeof(nlen));
            sha256_update(ctx, name, nlen);
            sha256_update(ctx, &vlen, sizeof(vlen));
            sha256_update(ctx, val, vlen);
        }
    }
    sha256_final(ctx, out_key);
}

static void maybe_prune_obsolete_cache_async(const char *cache_dir) {
#if defined(_WIN32)
    (void)cache_dir;
#else
    if (!cache_dir || !cache_dir[0]) {
        return;
    }
    static auto *s_mu = new std::mutex();
    static auto *s_seen = new std::unordered_set<std::string>();
    std::string dir(cache_dir);
    {
        std::lock_guard<std::mutex> lock(*s_mu);
        if (!s_seen->insert(dir).second) {
            return;
        }
    }
    if (::access(dir.c_str(), R_OK | W_OK | X_OK) != 0) {
        return;
    }
    const std::string marker = dir + "/.cache_version";
    auto read_marker = [](const std::string &path) -> uint32_t {
        const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) {
            return 0u;
        }
        char buf[32] {};
        const ssize_t n = ::read(fd, buf, sizeof(buf) - 1u);
        ::close(fd);
        if (n <= 0) {
            return 0u;
        }
        char *end = nullptr;
        const unsigned long v = std::strtoul(buf, &end, 10);
        return (end != buf && v <= UINT32_MAX) ? static_cast<uint32_t>(v) : 0u;
    };
    if (read_marker(marker) >= kDiskCacheVersion) {
        return;
    }
    try {
        // Capture only value-owned directory string; touch no globals so exit() cannot race destructors.
        std::thread([dir, marker]() {
            DIR *dp = ::opendir(dir.c_str());
            if (!dp) {
                return;
            }
            struct dirent *ent = nullptr;
            while ((ent = ::readdir(dp)) != nullptr) {
                const char *name = ent->d_name;
                if (!name || name[0] == '.') {
                    continue;
                }
                const size_t len = std::strlen(name);
                if (len <= 7u || std::memcmp(name + len - 7u, ".nvsass", 7u) != 0) {
                    continue;
                }
                const std::string full = dir + "/" + name;
#if defined(DT_REG) && defined(DT_UNKNOWN)
                if (ent->d_type != DT_REG) {
                    if (ent->d_type != DT_UNKNOWN) {
                        continue;
                    }
                    struct stat st {};
                    if (::lstat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                        continue;
                    }
                }
#else
                struct stat st {};
                if (::lstat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                    continue;
                }
#endif
                const int fd = ::open(full.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
                if (fd < 0) {
                    continue;
                }
                uint32_t hdr[2] {};
                const ssize_t n = ::read(fd, hdr, sizeof(hdr));
                ::close(fd);
                // Strictly '<' so an older running driver never deletes a newer driver's cached shaders.
                if (n == static_cast<ssize_t>(sizeof(hdr)) && hdr[0] == kCacheMagic && hdr[1] < kDiskCacheVersion) {
                    ::unlink(full.c_str());
                }
            }
            ::closedir(dp);

            // Re-check marker so we never downgrade a marker written concurrently by a newer driver.
            const int rfd = ::open(marker.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            if (rfd >= 0) {
                char buf[32] {};
                const ssize_t n = ::read(rfd, buf, sizeof(buf) - 1u);
                ::close(rfd);
                if (n > 0) {
                    char *end = nullptr;
                    const unsigned long v = std::strtoul(buf, &end, 10);
                    if (end != buf && v >= kDiskCacheVersion) {
                        return;
                    }
                }
            }
            const std::string tmp = marker + ".tmp." + std::to_string(static_cast<long>(::getpid()));
            const int wfd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
            if (wfd >= 0) {
                char out[32] {};
                const int olen = std::snprintf(out, sizeof(out), "%u\n", kDiskCacheVersion);
                const bool ok = (olen > 0 && ::write(wfd, out, static_cast<size_t>(olen)) == olen);
                ::close(wfd);
                if (!ok || ::rename(tmp.c_str(), marker.c_str()) != 0) {
                    ::unlink(tmp.c_str());
                }
            }
        }).detach();
    } catch (...) {
    }
#endif
}

bool cache_load_record(const char *cache_dir, const uint8_t key[32], CacheRecord &out_rec) {
    if (!cache_dir || !cache_dir[0]) {
        return false;
    }
    maybe_prune_obsolete_cache_async(cache_dir);
    const std::string path = std::string(cache_dir) + "/" + hex_key(key) + ".nvsass";
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }

    DiskHeader hdr {};
    if (!in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) {
        return false;
    }
    if (hdr.magic != kCacheMagic || hdr.version != kDiskCacheVersion) {
        return false;
    }
    if (std::memcmp(hdr.key, key, 32) != 0) {
        return false;
    }
    if (hdr.matrix_usage > NVAIR_MATRIX_UNKNOWN ||
        hdr.reflection.max_threads_per_threadgroup > 1024u ||
        hdr.code_size == 0 ||
        hdr.code_size > (64u * 1024u * 1024u) ||
        hdr.rodata_size > (64u * 1024u * 1024u) ||
        hdr.asm_size > (64u * 1024u * 1024u)) {
        return false;
    }

    unpack_disk_header(hdr, out_rec);

    out_rec.code.resize(hdr.code_size);
    if (!in.read(reinterpret_cast<char *>(out_rec.code.data()), hdr.code_size)) {
        return false;
    }
    out_rec.rodata.resize(hdr.rodata_size);
    if (hdr.rodata_size > 0 && !in.read(reinterpret_cast<char *>(out_rec.rodata.data()), hdr.rodata_size)) {
        return false;
    }
    out_rec.asm_str.resize(hdr.asm_size);
    if (hdr.asm_size > 0 && !in.read(&out_rec.asm_str[0], hdr.asm_size)) {
        return false;
    }
    return true;
}

bool cache_store_record(const char *cache_dir, const uint8_t key[32], const CacheRecord &rec) {
    if (!cache_dir || !cache_dir[0]) {
        return false;
    }
    make_dir_if_needed(cache_dir);
    maybe_prune_obsolete_cache_async(cache_dir);

    const std::string base = std::string(cache_dir) + "/" + hex_key(key);
    const std::string final_path = base + ".nvsass";
#if defined(_WIN32)
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    static std::atomic<uint64_t> s_tmp_seq {0};
    const uint64_t seq = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    const uint64_t tid_hash = static_cast<uint64_t>(std::hash<std::thread::id> {}(std::this_thread::get_id()));
    const std::string tmp_path =
        base + ".tmp." + std::to_string(pid) + "." + std::to_string(tid_hash) + "." + std::to_string(seq);

    DiskHeader hdr {};
    pack_disk_header(key, rec, hdr);
    // Explicit binary archives retain their format and lookup key across codegen revisions.
    hdr.version = kDiskCacheVersion;

    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            return false;
        }
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!rec.code.empty()) {
            out.write(reinterpret_cast<const char *>(rec.code.data()), static_cast<std::streamsize>(rec.code.size()));
        }
        if (!rec.rodata.empty()) {
            out.write(reinterpret_cast<const char *>(rec.rodata.data()),
                      static_cast<std::streamsize>(rec.rodata.size()));
        }
        if (!rec.asm_str.empty()) {
            out.write(rec.asm_str.data(), static_cast<std::streamsize>(rec.asm_str.size()));
        }
        if (!out.good()) {
            std::remove(tmp_path.c_str());
            return false;
        }
    }

#if defined(_WIN32)
    std::remove(final_path.c_str());
#endif
    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

bool cache_serialize_record(const uint8_t key[32], const CacheRecord &rec, std::vector<uint8_t> &out_blob) {
    if (!key ||
        rec.code.empty() ||
        rec.code.size() > (64u * 1024u * 1024u) ||
        rec.rodata.size() > (64u * 1024u * 1024u) ||
        rec.asm_str.size() > (64u * 1024u * 1024u)) {
        return false;
    }

    DiskHeader hdr {};
    pack_disk_header(key, rec, hdr);

    out_blob.resize(sizeof(hdr) + rec.code.size() + rec.rodata.size() + rec.asm_str.size());
    uint8_t *dst = out_blob.data();
    std::memcpy(dst, &hdr, sizeof(hdr));
    dst += sizeof(hdr);
    std::memcpy(dst, rec.code.data(), rec.code.size());
    dst += rec.code.size();
    if (!rec.rodata.empty()) {
        std::memcpy(dst, rec.rodata.data(), rec.rodata.size());
        dst += rec.rodata.size();
    }
    if (!rec.asm_str.empty()) {
        std::memcpy(dst, rec.asm_str.data(), rec.asm_str.size());
    }
    return true;
}

bool cache_deserialize_record(
    const void *data, size_t size, const uint8_t *expected_key, CacheRecord &out_rec, uint8_t out_key[32]) {
    if (!data || size < sizeof(DiskHeader)) {
        return false;
    }
    const auto *src = static_cast<const uint8_t *>(data);
    DiskHeader hdr {};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != kCacheMagic || hdr.version != kCacheFormatVersion) {
        return false;
    }
    if (expected_key && std::memcmp(hdr.key, expected_key, 32) != 0) {
        return false;
    }
    if (hdr.matrix_usage > NVAIR_MATRIX_UNKNOWN ||
        hdr.reflection.max_threads_per_threadgroup > 1024u ||
        hdr.code_size == 0 ||
        hdr.code_size > (64u * 1024u * 1024u) ||
        hdr.rodata_size > (64u * 1024u * 1024u) ||
        hdr.asm_size > (64u * 1024u * 1024u)) {
        return false;
    }
    const size_t need = sizeof(hdr) +
                        static_cast<size_t>(hdr.code_size) +
                        static_cast<size_t>(hdr.rodata_size) +
                        static_cast<size_t>(hdr.asm_size);
    if (size < need) {
        return false;
    }

    if (out_key) {
        std::memcpy(out_key, hdr.key, 32);
    }
    unpack_disk_header(hdr, out_rec);

    const uint8_t *code_ptr = src + sizeof(hdr);
    out_rec.code.assign(code_ptr, code_ptr + hdr.code_size);
    const uint8_t *rodata_ptr = code_ptr + hdr.code_size;
    if (hdr.rodata_size > 0) {
        out_rec.rodata.assign(rodata_ptr, rodata_ptr + hdr.rodata_size);
    } else {
        out_rec.rodata.clear();
    }
    const uint8_t *asm_ptr = rodata_ptr + hdr.rodata_size;
    if (hdr.asm_size > 0) {
        out_rec.asm_str.assign(reinterpret_cast<const char *>(asm_ptr), hdr.asm_size);
    } else {
        out_rec.asm_str.clear();
    }
    return true;
}

namespace {

using CacheKey32 = std::array<uint8_t, 32>;

struct CacheKey32Hash {
    size_t operator()(const CacheKey32 &k) const noexcept {
        uint64_t h0 = 0, h1 = 0;
        std::memcpy(&h0, k.data(), sizeof(h0));
        std::memcpy(&h1, k.data() + 8, sizeof(h1));
        return static_cast<size_t>(h0 ^ (h1 * 0x9e3779b97f4a7c15ull));
    }
};

struct MemCacheEntry {
    CacheKey32 key;
    std::shared_ptr<const CacheRecord> rec;
    size_t bytes = 0;
};

struct MemShaderCache {
    static constexpr size_t kMaxEntries = 4096u;
    static constexpr size_t kMaxBytes = 64u * 1024u * 1024u;

    std::mutex mu;
    std::list<MemCacheEntry> lru;
    std::unordered_map<CacheKey32, std::list<MemCacheEntry>::iterator, CacheKey32Hash> index;
    size_t total_bytes = 0;
};

static bool mem_cache_enabled() {
    static const bool enabled = []() {
        const char *e = std::getenv("NVMTL_NO_MEM_SHADER_CACHE");
        return !(e && e[0] == '1');
    }();
    return enabled;
}

static MemShaderCache &mem_shader_cache() {
    static auto *cache = new MemShaderCache();
    return *cache;
}

static size_t estimate_record_bytes(const CacheRecord &rec) {
    return sizeof(CacheRecord) + rec.code.size() + rec.rodata.size() + rec.asm_str.size();
}

} // namespace

std::shared_ptr<const CacheRecord> cache_mem_lookup(const uint8_t key[32]) {
    if (!key || !mem_cache_enabled()) {
        return nullptr;
    }
    CacheKey32 k {};
    std::memcpy(k.data(), key, 32);
    MemShaderCache &c = mem_shader_cache();
    std::lock_guard<std::mutex> g(c.mu);
    auto it = c.index.find(k);
    if (it == c.index.end()) {
        return nullptr;
    }
    if (it->second != c.lru.begin()) {
        c.lru.splice(c.lru.begin(), c.lru, it->second);
    }
    return it->second->rec;
}

void cache_mem_insert(const uint8_t key[32], std::shared_ptr<const CacheRecord> rec) {
    if (!key || !rec || rec->code.empty() || !mem_cache_enabled()) {
        return;
    }
    const size_t entry_bytes = estimate_record_bytes(*rec);
    if (entry_bytes > MemShaderCache::kMaxBytes / 2u) {
        return;
    }
    CacheKey32 k {};
    std::memcpy(k.data(), key, 32);
    MemShaderCache &c = mem_shader_cache();
    std::lock_guard<std::mutex> g(c.mu);
    auto it = c.index.find(k);
    if (it != c.index.end()) {
        c.total_bytes -= it->second->bytes;
        it->second->rec = std::move(rec);
        it->second->bytes = entry_bytes;
        c.total_bytes += entry_bytes;
        if (it->second != c.lru.begin()) {
            c.lru.splice(c.lru.begin(), c.lru, it->second);
        }
    } else {
        c.lru.push_front(MemCacheEntry {k, std::move(rec), entry_bytes});
        c.index.emplace(k, c.lru.begin());
        c.total_bytes += entry_bytes;
    }
    while (c.lru.size() > MemShaderCache::kMaxEntries || c.total_bytes > MemShaderCache::kMaxBytes) {
        const auto &back = c.lru.back();
        c.total_bytes -= back.bytes;
        c.index.erase(back.key);
        c.lru.pop_back();
    }
}

}

extern "C" void nvair_sha256(const void *data, size_t size, uint8_t out_hash[32]) {
    nvair::Sha256Ctx ctx;
    nvair::sha256_init(ctx);
    if (data && size > 0) {
        nvair::sha256_update(ctx, data, size);
    }
    nvair::sha256_final(ctx, out_hash);
}

extern "C" uint64_t nvair_visible_function_id(const char *name,
                                              const void *bitcode,
                                              size_t bitcode_size,
                                              const NVAirFunctionConstant *fconsts,
                                              uint32_t num_fconsts) {
    nvair::Sha256Ctx ctx;
    nvair::sha256_init(ctx);
    const char *n = name ? name : "";
    nvair::sha256_update(ctx, n, std::strlen(n) + 1);

    // Hash the bitcode slice so identically named functions specialized by the frontend stay distinct.
    const auto *bc = static_cast<const uint8_t *>(bitcode);
    size_t bc_sz = bitcode_size;
    std::vector<nvair::MetallibSlice> slices;
    if (bc && bc_sz >= 4 && std::memcmp(bc, "MTLB", 4) == 0) {
        std::string err;
        if (nvair::parse_metallib_container(bc, bc_sz, slices, err) == NVAIR_OK && !slices.empty()) {
            const nvair::MetallibSlice *picked = &slices[0];
            if (n[0] != '\0') {
                for (const auto &sl : slices) {
                    if (std::strcmp(sl.entry.name, n) == 0) {
                        picked = &sl;
                        break;
                    }
                }
            }
            bc = picked->bitcode_ptr;
            bc_sz = picked->bitcode_size;
        }
    }
    const uint64_t bc_len64 = static_cast<uint64_t>(bc_sz);
    nvair::sha256_update(ctx, &bc_len64, sizeof(bc_len64));
    if (bc && bc_sz > 0) {
        nvair::sha256_update(ctx, bc, bc_sz);
    }

    if (fconsts && num_fconsts > 0) {
        std::vector<uint32_t> order(num_fconsts);
        for (uint32_t i = 0; i < num_fconsts; ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (fconsts[a].is_named != fconsts[b].is_named) {
                return fconsts[a].is_named < fconsts[b].is_named;
            }
            if (fconsts[a].is_named) {
                return std::strncmp(fconsts[a].name, fconsts[b].name, sizeof(fconsts[a].name)) < 0;
            }
            return fconsts[a].index < fconsts[b].index;
        });
        for (uint32_t idx : order) {
            const NVAirFunctionConstant &fc = fconsts[idx];
            const uint32_t sz = std::min<uint32_t>(fc.byte_size, sizeof(fc.data));
            nvair::sha256_update(ctx, &fc.is_named, sizeof(fc.is_named));
            if (fc.is_named) {
                const size_t nlen = strnlen(fc.name, sizeof(fc.name));
                const uint32_t nlen32 = static_cast<uint32_t>(nlen);
                nvair::sha256_update(ctx, &nlen32, sizeof(nlen32));
                if (nlen > 0u) {
                    nvair::sha256_update(ctx, fc.name, nlen);
                }
            } else {
                nvair::sha256_update(ctx, &fc.index, sizeof(fc.index));
            }
            nvair::sha256_update(ctx, &sz, sizeof(sz));
            if (sz > 0) {
                nvair::sha256_update(ctx, fc.data, sz);
            }
        }
    }
    uint8_t digest[32] {};
    nvair::sha256_final(ctx, digest);
    uint32_t id32 = (static_cast<uint32_t>(digest[0])) |
                    (static_cast<uint32_t>(digest[1]) << 8) |
                    (static_cast<uint32_t>(digest[2]) << 16) |
                    (static_cast<uint32_t>(digest[3]) << 24);
    // Bit 0 is forced on so valid function IDs are always non-zero and fit 32-bit addrspace(0) fn pointers.
    id32 |= 1u;
    return static_cast<uint64_t>(id32);
}

extern "C" uint8_t nvair_blob_matrix_usage(const void *data, size_t size) {
    if (!data || size < sizeof(nvair::DiskHeader))
        return NVAIR_MATRIX_UNKNOWN;
    const auto *bytes = static_cast<const uint8_t *>(data);
    uint32_t magic, version;
    std::memcpy(&magic, bytes + offsetof(nvair::DiskHeader, magic), sizeof(magic));
    std::memcpy(&version, bytes + offsetof(nvair::DiskHeader, version), sizeof(version));
    if (magic != nvair::kCacheMagic || version != nvair::kCacheFormatVersion)
        return NVAIR_MATRIX_UNKNOWN;
    return bytes[offsetof(nvair::DiskHeader, matrix_usage)];
}
