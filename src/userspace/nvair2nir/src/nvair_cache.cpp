//
// nvair_cache.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvair_internal.hpp"
#include "nvair2nir/binding_types.hpp"
#include "../../nv_device_profile.h"
#include "compiler/shader_enums.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

namespace nvair {

static constexpr uint32_t kCacheMagic = 0x4E565343u;
static constexpr uint32_t kCacheFormatVersion = 51u;
static constexpr uint8_t kEarlyFragmentTests = 1u << 1;
static constexpr uint32_t kDiskCacheVersion = NVAIR_CODEGEN_REVISION;

static void sha256_update(CC_SHA256_CTX &ctx, const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    while (len) {
        const auto chunk = static_cast<CC_LONG>(std::min<size_t>(len, UINT32_MAX));
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        len -= chunk;
    }
}

static std::string hex_key(const uint8_t key[32]) {
    static const char kHex[] = "0123456789abcdef";
    constexpr size_t keyBytes = sizeof(NVAirShaderResult::cache_key);
    constexpr unsigned digitBits = 4;
    constexpr unsigned digitMask = (1u << digitBits) - 1;
    std::string s(keyBytes * 2, '0');
    for (size_t i = 0; i < keyBytes; ++i) {
        s[i * 2] = kHex[key[i] >> digitBits];
        s[i * 2 + 1] = kHex[key[i] & digitMask];
    }
    return s;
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

static_assert(NVAIR_MAX_VARYINGS == MAX_VARYING);

static bool valid_stage_io(NVAirStage stage, const NVAirStageIO &io) {
    const auto slot = io.semantic_slot;
    if (io.user_location >= MAX_VARYING)
        return false;
    if (!io.is_output) {
        if (stage == NVAIR_STAGE_VERTEX)
            return slot == VERT_ATTRIB_GENERIC0 + io.user_location;
        return stage == NVAIR_STAGE_FRAGMENT && slot == VARYING_SLOT_VAR0 + io.user_location;
    }
    if (stage == NVAIR_STAGE_FRAGMENT)
        return slot == FRAG_RESULT_DEPTH ||
               slot == FRAG_RESULT_SAMPLE_MASK ||
               (slot >= FRAG_RESULT_DATA0 && slot < FRAG_RESULT_DATA0 + NVAIR_MAX_COLOR_TARGETS);
    if (stage == NVAIR_STAGE_VERTEX && (slot == VARYING_SLOT_POS ||
                                        slot == VARYING_SLOT_PSIZ ||
                                        slot == VARYING_SLOT_LAYER ||
                                        slot == VARYING_SLOT_VIEWPORT ||
                                        slot == VARYING_SLOT_CLIP_DIST0 ||
                                        slot == VARYING_SLOT_CLIP_DIST1))
        return true;
    return (stage == NVAIR_STAGE_VERTEX || stage == NVAIR_STAGE_MESH) && slot == VARYING_SLOT_VAR0 + io.user_location;
}

static bool valid_cache_header(const DiskHeader &hdr, bool disk, size_t bytes, const uint8_t *key) {
    constexpr size_t instructionBytes = sizeof(uint32_t[4]);
    const auto *profile = nv_gpu_profile(hdr.sm);
    const auto &r = hdr.reflection;
    if (hdr.version != (disk ? kDiskCacheVersion : kCacheFormatVersion) ||
        hdr.magic != kCacheMagic ||
        (key && std::memcmp(hdr.key, key, sizeof(hdr.key))) ||
        !profile ||
        hdr.stage > NVAIR_STAGE_OBJECT ||
        r.stage != hdr.stage ||
        r.patch_points > NVAIR_MAX_PATCH_POINTS ||
        (r.patch_enabled && r.stage != NVAIR_STAGE_VERTEX) ||
        (!r.patch_enabled && (r.patch_points || r.patch_quad)) ||
        (r.stage_input_buffer_mask &&
         (r.stage != NVAIR_STAGE_COMPUTE || (r.stage_input_buffer_mask >> NV_ROOT_CBUF_MAX_BUFFERS))) ||
        !hdr.code_size ||
        hdr.code_size % instructionBytes ||
        hdr.code_size / instructionBytes != hdr.num_instrs ||
        hdr.code_size > kMaxSectionBytes ||
        hdr.rodata_size > kMaxSectionBytes ||
        hdr.asm_size > kMaxSectionBytes ||
        bytes != sizeof(hdr) + hdr.code_size + hdr.rodata_size + hdr.asm_size ||
        hdr.matrix_usage > NVAIR_MATRIX_UNKNOWN ||
        r.max_threads_per_threadgroup > NVAIR_MAX_WORKGROUP_THREADS ||
        hdr.prefer_unsplit_single_warp > 1 ||
        r.num_stage_ios > NVAIR_MAX_STAGE_IOS ||
        r.num_bindings > NVAIR_MAX_BINDINGS ||
        r.num_hw_cbufs > NV_MAX_HW_CBUFS ||
        r.num_inline_samplers > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS ||
        !std::memchr(r.entry_name, 0, sizeof(r.entry_name)))
        return false;
    const auto &local = hdr.local_size;
    const bool compute = hdr.stage == NVAIR_STAGE_COMPUTE;
    const bool mesh = hdr.stage == NVAIR_STAGE_MESH || hdr.stage == NVAIR_STAGE_OBJECT;
    const uint32_t sharedLimit = std::min<uint32_t>(UINT16_MAX, profile->limits.shared_kib * 1024u);
    if (hdr.slm_size > nv_max_slm_per_lane(profile->classes.compute) ||
        hdr.smem_size > ((compute || mesh) ? sharedLimit : 0u) ||
        hdr.smem_scratch_per_thread % sizeof(uint32_t) ||
        hdr.smem_scratch_per_thread > (compute ? hdr.smem_size / NVAIR_WARP_SIZE : 0u) ||
        hdr.task_payload_smem_size % NVAIR_PAYLOAD_ALIGNMENT ||
        hdr.task_payload_smem_size > (hdr.stage == NVAIR_STAGE_OBJECT ? hdr.smem_size : 0u))
        return false;
    if ((compute || mesh) && !nvair_workgroup_threads(local[0], local[1], local[2]))
        return false;
    if (mesh && (local[0] > NVAIR_WARP_SIZE || local[1] != 1 || local[2] != 1))
        return false;
    auto validFlag = [](const bool &flag) { return *reinterpret_cast<const uint8_t *>(&flag) <= 1u; };
    if (!validFlag(r.entry.group.fixed) ||
        !validFlag(r.has_fixed_workgroup_size) ||
        !nvair_cached_stage_matches(r.entry.stage, &r.entry.group, hdr.stage, &r, local) ||
        (hdr.stage == NVAIR_STAGE_OBJECT &&
         !nvair_object_storage_matches(&r.object_storage, &r, hdr.task_payload_smem_size, hdr.smem_size)))
        return false;
    const auto &wg = r.workgroup_size;
    if (r.has_fixed_workgroup_size &&
        (!nvair_workgroup_threads(wg[0], wg[1], wg[2]) || !nvair_workgroup_fits(&r, wg[0], wg[1], wg[2])))
        return false;
    uint32_t directSlots = 0;
    for (uint32_t i = 0; i < r.num_bindings; ++i) {
        const auto &b = r.bindings[i];
        uint32_t limit;
        switch (b.kind) {
        case NVAIR_BINDING_BUFFER:
        case NVAIR_BINDING_INDIRECT_BUFFER:
        case NVAIR_BINDING_VISIBLE_FUNCTION_TABLE:
        case NVAIR_BINDING_INTERSECTION_FUNCTION_TABLE:
        case NVAIR_BINDING_PRIMITIVE_ACCELERATION_STRUCTURE:
        case NVAIR_BINDING_INSTANCE_ACCELERATION_STRUCTURE:
            limit = NV_ROOT_CBUF_MAX_BUFFERS;
            break;
        case NVAIR_BINDING_THREADGROUP:
            limit = NV_ROOT_CBUF_MAX_TG_BUFFERS;
            break;
        case NVAIR_BINDING_TEXTURE:
            if (!validFlag(b.texture.is_depth))
                return false;
            limit = NV_ROOT_CBUF_MAX_TEXTURES;
            break;
        case NVAIR_BINDING_SAMPLER:
            limit = NV_ROOT_CBUF_MAX_SAMPLERS;
            break;
        case NVAIR_BINDING_OBJECT_PAYLOAD:
            limit = 1;
            break;
        default:
            return false;
        }
        if (b.slot >= limit ||
            !validFlag(b.unused) ||
            !valid_binding_type(b) ||
            b.array_size > limit - b.slot ||
            b.access < NVAIR_ACCESS_READ ||
            b.access > NVAIR_ACCESS_SAMPLE ||
            !std::memchr(b.name, 0, sizeof(b.name)))
            return false;
        if (b.kind == NVAIR_BINDING_BUFFER && b.address_space == NVAIR_ADDRESS_SPACE_DEVICE && b.array_size == 1)
            directSlots |= 1u << b.slot;
    }
    const uint32_t masks = r.disjoint_ro_buffer_mask | r.writable_buffer_mask;
    if (!validFlag(r.stencil_reference.enabled) ||
        (r.stencil_reference.enabled && (r.stage != NVAIR_STAGE_FRAGMENT || (hdr.flags & kEarlyFragmentTests))))
        return false;
    if (!validFlag(r.has_untracked_global_writes) ||
        !validFlag(r.requires_disjoint_buffers) ||
        (masks & ~directSlots) ||
        (r.disjoint_ro_buffer_mask & r.writable_buffer_mask) ||
        (r.has_untracked_global_writes && r.disjoint_ro_buffer_mask) ||
        (r.requires_disjoint_buffers && (!r.disjoint_ro_buffer_mask || !r.writable_buffer_mask)) ||
        (!compute && (masks || r.has_untracked_global_writes)))
        return false;
    uint32_t inputs = 0, outputs = 0;
    for (uint32_t i = 0; i < r.num_stage_ios; ++i) {
        const auto &io = r.stage_ios[i];
        if (!validFlag(io.is_output) ||
            !validFlag(io.is_per_primitive) ||
            (io.is_output ? ++outputs > NVAIR_MAX_STAGE_OUTPUTS : ++inputs > NVAIR_MAX_VARYINGS) ||
            !valid_stage_io(r.stage, io) ||
            !io.components ||
            io.components > 4 ||
            io.interp > NVAIR_INTERP_FLAT ||
            !std::memchr(io.name, 0, sizeof(io.name)) ||
            !std::memchr(io.attr_name, 0, sizeof(io.attr_name)))
            return false;
    }
    for (uint32_t i = 0; i < r.num_hw_cbufs; ++i)
        if (r.hw_cbuf_slots[i] >= NV_ROOT_CBUF_MAX_BUFFERS || r.hw_cbuf_max_bytes[i] > NV_HW_CBUF_MAX_BYTES)
            return false;
    return true;
}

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
                                     (rec.early_fragment_tests ? kEarlyFragmentTests : 0u) |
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
    out_rec.early_fragment_tests = (hdr.flags & kEarlyFragmentTests) != 0u;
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
    out_rec.prefer_unsplit_single_warp = hdr.prefer_unsplit_single_warp;
}

bool ShaderCache::load(const uint8_t *key, CacheRecord &out) {
    std::lock_guard lock(mutex);
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (std::memcmp(it->key, key, sizeof(it->key)))
            continue;
        // Each caller owns its copy even if another thread immediately evicts the record.
        out = it->record;
        entries.splice(entries.begin(), entries, it);
#ifdef DEBUG
        if (count_hits)
            ++memory_hits;
#endif
        return true;
    }
    return false;
}

void ShaderCache::store(const uint8_t *key, CacheRecord &&record) {
    // Charge retained capacities, inline reflection, the string terminator and both list links.
    const size_t charge = sizeof(Entry) +
                          2 * sizeof(void *) +
                          record.code.capacity() +
                          record.rodata.capacity() +
                          record.asm_str.capacity() +
                          1;
    if (charge > kByteBudget || record.code.empty())
        return;
    std::lock_guard lock(mutex);
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (!std::memcmp(it->key, key, sizeof(it->key))) {
            entries.splice(entries.begin(), entries, it);
            return;
        }
    }
    while (bytes > kByteBudget - charge) {
        bytes -= entries.back().bytes;
        entries.pop_back();
    }
    auto &entry = entries.emplace_front();
    std::memcpy(entry.key, key, sizeof(entry.key));
    entry.record = std::move(record);
    entry.bytes = charge;
    bytes += charge;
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

bool valid_function_constants(const NVAirFunctionConstant *constants, uint32_t count) {
    if (!constants && count)
        return false;
    for (uint32_t i = 0; i < count; ++i) {
        if (!constants[i].byte_size || constants[i].byte_size > sizeof(constants[i].data))
            return false;
    }
    return true;
}

NVAirStatus select_library_function(
    const uint8_t *&data, size_t &size, const char *name, NVAirStage &stage, std::string &err) {
    if (!data || size < 4)
        return NVAIR_ERR_INVALID_ARG;
    if (std::memcmp(data, "MTLB", 4))
        return NVAIR_OK;
    std::vector<MetallibSlice> slices;
    auto status = parse_metallib_container(data, size, slices, err);
    if (status != NVAIR_OK)
        return status;
    for (const auto &slice : slices) {
        if (name && *name && std::strcmp(slice.entry.name, name))
            continue;
        data = slice.bitcode_ptr;
        size = slice.bitcode_size;
        stage = slice.entry.stage;
        return NVAIR_OK;
    }
    err = "Metallib function not found";
    return NVAIR_ERR_ENTRY_NOT_FOUND;
}

void compute_compile_cache_key(uint8_t sm,
                               uint16_t chipset,
                               const uint8_t *bitcode,
                               size_t bitcode_size,
                               const NVAirCompileOptions *opts,
                               uint8_t out_key[32]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    sha256_update(ctx, &kDiskCacheVersion, sizeof(kDiskCacheVersion));
    sha256_update(ctx, &sm, sizeof(sm));
    sha256_update(ctx, &chipset, sizeof(chipset));
    sha256_update(ctx, &bitcode_size, sizeof(bitcode_size));
    if (bitcode && bitcode_size > 0) {
        sha256_update(ctx, bitcode, bitcode_size);
    }
    if (opts) {
        auto hash_name = [&](const char *name) {
            const char *value = name ? name : "";
            sha256_update(ctx, value, std::strlen(value) + 1);
        };
        hash_name(opts->entry_name);
        if (opts->stage_input)
            sha256_update(ctx, opts->stage_input, sizeof(*opts->stage_input));
        sha256_update(ctx, &opts->dump_nir, sizeof(opts->dump_nir));
        sha256_update(ctx, &opts->skip_cache, sizeof(opts->skip_cache));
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
        sha256_update(ctx, &opts->fragment_interlock, sizeof(opts->fragment_interlock));
        sha256_update(ctx, &opts->raytracing_runtime_size, sizeof(opts->raytracing_runtime_size));
        if (opts->raytracing_runtime_size)
            sha256_update(ctx, opts->raytracing_runtime, opts->raytracing_runtime_size);
        sha256_update(ctx, &opts->assume_disjoint_ro_buffer_mask, sizeof(opts->assume_disjoint_ro_buffer_mask));
        auto hash_fconsts = [&](const NVAirFunctionConstant *fcs, uint32_t count) {
            if (!fcs || count == 0u) {
                return;
            }
            for (uint32_t fi = 0u; fi < count; ++fi) {
                const NVAirFunctionConstant &fc = fcs[fi];
                const uint32_t sz = fc.byte_size;
                sha256_update(ctx, &fc.index, sizeof(fc.index));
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
                hash_name(lf.name);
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
        if (opts->gl_point_size_slot) {
            sha256_update(ctx, &opts->gl_point_size_slot, sizeof(opts->gl_point_size_slot));
        }
    }
    CC_SHA256_Final(out_key, &ctx);
}

bool cache_load_record(const char *cache_dir, const uint8_t key[32], CacheRecord &out_rec) {
    if (!cache_dir || !cache_dir[0]) {
        return false;
    }
    const std::string path = std::string(cache_dir) + "/" + hex_key(key) + ".nvsass";
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(DiskHeader)) ||
        st.st_size > static_cast<off_t>(192u * 1024u * 1024u)) {
        ::close(fd);
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    uint8_t stack_buf[32768];
    std::vector<uint8_t> heap_buf;
    uint8_t *raw = stack_buf;
    if (file_size > sizeof(stack_buf)) {
        heap_buf.resize(file_size);
        raw = heap_buf.data();
    }
    size_t got = 0u;
    while (got < file_size) {
        const ssize_t n = ::read(fd, raw + got, file_size - got);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            ::close(fd);
            return false;
        }
        if (n == 0) {
            break;
        }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    if (got < file_size) {
        return false;
    }

    DiskHeader hdr {};
    std::memcpy(&hdr, raw, sizeof(hdr));
    if (!valid_cache_header(hdr, true, file_size, key)) {
        return false;
    }

    unpack_disk_header(hdr, out_rec);

    const uint8_t *code_ptr = raw + sizeof(hdr);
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

bool cache_store_record(const char *cache_dir, const uint8_t key[32], const CacheRecord &rec) {
    if (!cache_dir || !cache_dir[0]) {
        return false;
    }
    mkdir(cache_dir, 0755);

    const std::string base = std::string(cache_dir) + "/" + hex_key(key);
    const std::string final_path = base + ".nvsass";
    const int pid = static_cast<int>(getpid());
    static std::atomic<uint64_t> s_tmp_seq {0};
    const uint64_t seq = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    const uint64_t tid_hash = static_cast<uint64_t>(std::hash<std::thread::id> {}(std::this_thread::get_id()));
    const std::string tmp_path =
        base + ".tmp." + std::to_string(pid) + "." + std::to_string(tid_hash) + "." + std::to_string(seq);

    DiskHeader hdr {};
    pack_disk_header(key, rec, hdr);
    // Disk entries and archive keys share the codegen revision. Archive blobs use a separate format version.
    hdr.version = kDiskCacheVersion;
    if (!valid_cache_header(hdr, true, sizeof(hdr) + rec.code.size() + rec.rodata.size() + rec.asm_str.size(), key))
        return false;

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        return false;
    }
    struct iovec iov[4];
    int iovcnt = 0;
    iov[iovcnt++] = {&hdr, sizeof(hdr)};
    if (!rec.code.empty()) {
        iov[iovcnt++] = {const_cast<uint8_t *>(rec.code.data()), rec.code.size()};
    }
    if (!rec.rodata.empty()) {
        iov[iovcnt++] = {const_cast<uint8_t *>(rec.rodata.data()), rec.rodata.size()};
    }
    if (!rec.asm_str.empty()) {
        iov[iovcnt++] = {const_cast<char *>(rec.asm_str.data()), rec.asm_str.size()};
    }
    int idx = 0;
    bool ok = true;
    while (idx < iovcnt) {
        const ssize_t n = ::writev(fd, iov + idx, iovcnt - idx);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            ok = false;
            break;
        }
        size_t rem = static_cast<size_t>(n);
        while (idx < iovcnt && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            ++idx;
        }
        if (idx < iovcnt && rem > 0u) {
            iov[idx].iov_base = static_cast<uint8_t *>(iov[idx].iov_base) + rem;
            iov[idx].iov_len -= rem;
        }
    }
    const int close_rc = ::close(fd);
    if (!ok || close_rc != 0 || ::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

void cache_store_record_async(const char *cache_dir, const uint8_t key[32], const CacheRecord &rec) {
    if (!cache_dir || !cache_dir[0] || !key) {
        return;
    }
    static const bool s_sync = []() {
        const char *e = std::getenv("NVMTL_SYNC_SHADER_CACHE");
        return e && e[0] == '1';
    }();
    if (s_sync) {
        (void)cache_store_record(cache_dir, key, rec);
        return;
    }
    static dispatch_queue_t s_write_queue = []() {
        dispatch_queue_attr_t attr =
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        return dispatch_queue_create("com.lzhoang2801.nvair.cacheWrite", attr);
    }();
    static std::atomic<uint32_t> s_pending {0u};
    constexpr uint32_t kMaxPendingWrites = 128u;
    if (s_pending.fetch_add(1u, std::memory_order_acq_rel) >= kMaxPendingWrites) {
        s_pending.fetch_sub(1u, std::memory_order_acq_rel);
        return;
    }
    struct WriteTask {
        std::string dir;
        std::array<uint8_t, 32> key;
        CacheRecord rec;
    };
    auto *task = new WriteTask {std::string(cache_dir), {}, rec};
    std::memcpy(task->key.data(), key, 32);
    dispatch_async_f(s_write_queue, task, [](void *ctx) {
        std::unique_ptr<WriteTask> t(static_cast<WriteTask *>(ctx));
        (void)cache_store_record(t->dir.c_str(), t->key.data(), t->rec);
        s_pending.fetch_sub(1u, std::memory_order_acq_rel);
    });
}

bool cache_serialize_record(const uint8_t key[32], const CacheRecord &rec, std::vector<uint8_t> &out_blob) {
    if (!key)
        return false;
    DiskHeader hdr {};
    pack_disk_header(key, rec, hdr);
    const size_t size = sizeof(hdr) + rec.code.size() + rec.rodata.size() + rec.asm_str.size();
    if (!valid_cache_header(hdr, false, size, key))
        return false;
    out_blob.resize(size);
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
    const auto *src = static_cast<const uint8_t *>(data);
    DiskHeader hdr {};
    if (!data || size < sizeof(hdr))
        return false;
    std::memcpy(&hdr, data, sizeof(hdr));
    if (!valid_cache_header(hdr, false, size, expected_key))
        return false;

    if (out_key) {
        std::memcpy(out_key, hdr.key, 32);
    }
    unpack_disk_header(hdr, out_rec);

    const uint8_t *code_ptr = src + sizeof(hdr);
    out_rec.code.assign(code_ptr, code_ptr + hdr.code_size);
    const uint8_t *rodata_ptr = code_ptr + hdr.code_size;
    const uint8_t *asm_ptr = rodata_ptr + hdr.rodata_size;
    out_rec.rodata.assign(rodata_ptr, asm_ptr);
    out_rec.asm_str.assign(reinterpret_cast<const char *>(asm_ptr), hdr.asm_size);
    return true;
}

}

extern "C" void nvair_sha256(const void *data, size_t size, uint8_t out_hash[32]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    if (data && size > 0) {
        nvair::sha256_update(ctx, data, size);
    }
    CC_SHA256_Final(out_hash, &ctx);
}

uint64_t nvair::hash_visible_function(
    const char *name, const uint8_t *bc, size_t bc_sz, const NVAirFunctionConstant *fconsts, uint32_t num_fconsts) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const char *n = name ? name : "";
    nvair::sha256_update(ctx, n, std::strlen(n) + 1);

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
        std::sort(
            order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return fconsts[a].index < fconsts[b].index; });
        for (uint32_t idx : order) {
            const NVAirFunctionConstant &fc = fconsts[idx];
            const uint32_t sz = fc.byte_size;
            nvair::sha256_update(ctx, &fc.index, sizeof(fc.index));
            nvair::sha256_update(ctx, &sz, sizeof(sz));
            if (sz > 0) {
                nvair::sha256_update(ctx, fc.data, sz);
            }
        }
    }
    uint8_t digest[32] {};
    CC_SHA256_Final(digest, &ctx);
    uint32_t id32 = (static_cast<uint32_t>(digest[0])) |
                    (static_cast<uint32_t>(digest[1]) << 8) |
                    (static_cast<uint32_t>(digest[2]) << 16) |
                    (static_cast<uint32_t>(digest[3]) << 24);
    // The intersection table reserves zero for empty slots and one for opaque triangles.
    id32 |= 1u;
    return id32 == 1u ? 2u : id32;
}
