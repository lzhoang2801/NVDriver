//
// air_nir_bridge.hpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVAIR2NIR_AIR_NIR_BRIDGE_HPP
#define NVAIR2NIR_AIR_NIR_BRIDGE_HPP

#include "nvair_internal.hpp"
#include <bit>
#include <memory>

#include "compiler/nir/nir.h"
#include "nouveau/compiler/nak_private.h"
#include "../../nv_device_profile.h"

struct NVAirCompiler {
    const struct nv_device_info dev;
    struct nak_compiler *nak;
    uint8_t matrix_k;
    const uint32_t qmd_size;
    nvair::ShaderCache cache;
};

namespace nvair {

inline constexpr uint32_t kSharedMemoryAlignment = 256u;

struct ResultHolder {
    NVAirShaderResult pub;
    std::vector<uint8_t> code;
    std::vector<uint8_t> rodata;
    std::string asm_str;
    std::string nir_str;
};

struct IntersectionCallback {
    static constexpr size_t table_argument = 4;
    AirEntryPoint entry;
    std::unordered_map<const AirInst *, AirInst> calls;
};

struct LinkedAirUnit {
    std::unique_ptr<IntersectionCallback> callback;
    uint32_t function_index = kInvalidId;
    uint64_t function_id = 0;
    AirModule mod;
    NVAirCompileOptions opts {};
};

NVAirStatus link_raytracing_runtime(const NVAirCompileOptions &opts,
                                    const AirModule &mod,
                                    std::vector<LinkedAirUnit> &units,
                                    std::string &err);

struct ScratchRegionInfo {
    uint32_t start = 0;
    uint32_t end = 0;
    bool ever_dynamic = false;
};

struct ScratchLayoutInfo {
    std::vector<ScratchRegionInfo> regions;
    bool has_untracked_ptr = false;
};

NVAirStatus translate_air_to_nir(const AirModule &mod,
                                 const AirEntryPoint &ep,
                                 const struct nak_compiler *nak,
                                 const NVAirCompileOptions *opts,
                                 const std::vector<LinkedAirUnit> *linked_units,
                                 nir_shader **out_nir,
                                 NVAirReflection &out_reflection,
                                 std::vector<uint8_t> *out_rodata,
                                 std::string &out_err,
                                 ScratchLayoutInfo *out_scratch_layout,
                                 uint8_t target_sm);

NVAirStatus nvair_validate_nir_for_nak(const nir_shader *nir,
                                       const struct nv_device_info *dev,
                                       bool post_lower,
                                       std::string &out_err,
                                       uint8_t matrix_k,
                                       bool *requires_matrix = nullptr);

NVAirStatus nvair_validate_qmd_for_nak(const struct nv_device_info &dev,
                                       const struct nak_shader_info &info,
                                       const struct nak_qmd_info &qmd_info);

NVAirStatus nvair_validate_sph_for_nak(const struct nv_device_info *dev, const nir_shader *nir, std::string &out_err);

NVAirStatus compile_checked(NVAirCompiler *compiler,
                            nir_shader *nir,
                            const NVAirCompileOptions *options,
                            struct nak_shader_bin *&bin,
                            std::string &err,
                            bool *requires_matrix = nullptr);

nir_def *emit_load_global(nir_builder *b,
                          unsigned comps,
                          unsigned bit_size,
                          nir_def *addr,
                          uint32_t align,
                          bool is_const,
                          gl_access_qualifier access);
void emit_store_global(nir_builder *b, nir_def *val, nir_def *addr, uint32_t align, gl_access_qualifier access);

bool nvair_opt_promote_scratch(nir_shader *nir, ScratchLayoutInfo *layout, bool allow_partial = true);
bool nvair_opt_lower_scratch_to_smem(nir_shader *nir,
                                     const struct nv_device_info &dev,
                                     const NVAirReflection &refl,
                                     const NVAirCompileOptions *opts,
                                     uint16_t *out_scratch_per_thread,
                                     bool split_stack,
                                     uint32_t *stack_accesses);
struct FixedCbufReads {
    uint8_t bank[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t span[NV_ROOT_CBUF_MAX_BUFFERS];

    void lower(nir_shader *nir, const NVAirReflection &refl);
    void apply(NVAirReflection &refl) const;
};

inline bool is_shared_access(nir_intrinsic_op op) {
    return op == nir_intrinsic_load_shared ||
           op == nir_intrinsic_store_shared ||
           op == nir_intrinsic_shared_atomic ||
           op == nir_intrinsic_shared_atomic_swap;
}

bool nvair_can_bound_shared(nir_shader *shader);
void nvair_guard_shared(nir_shader *shader);
void nvair_lower_byte_pitch_reads(nir_function_impl *impl);
bool nvair_specialize_reads(nir_shader *shader, unsigned budget);
void nvair_opt_predicate_zero_loads(nir_shader *shader, const NVAirReflection &refl, const FixedCbufReads &reads);
void nvair_opt_compute_branches(nir_shader *shader);
unsigned nvair_opt_global_chunks(nir_shader *shader);
bool nvair_opt_pipeline_tiles(nir_shader *shader);
void nvair_opt_strip_mine_loops(nir_shader *nir);
void nvair_mark_dont_unroll_barrier_loops(nir_shader *nir);
void split_64bit_phis_to_u32(nir_shader *nir);
void nvair_opt_fuse_dp4a(nir_shader *nir);
nir_def *match_disjoint_ior(nir_def *index, uint64_t &offset);
void nvair_opt_canonicalize_disjoint_ior_addr(nir_shader *nir);
void nvair_opt_fold_ldsm_movm(nir_shader *nir);

inline uint32_t hmma_flags(nak_cmat_type type) {
    nak_nir_cmat_mul_add_flags flags {};
    flags.cmat_type = type;
    flags.a_type = flags.b_type = GLSL_TYPE_FLOAT16;
    return std::bit_cast<uint32_t>(flags);
}

void nvair_opt_fuse_hmma_m16(nir_shader *nir);
void nvair_opt_fuse_hmma_k16(nir_shader *nir);
void nvair_opt_fuse_ldsm(nir_shader *nir);

bool lower_nvair_sysval_intrin(nir_builder *b, nir_intrinsic_instr *intrin, void *cb_data);
ResultHolder *alloc_error_result(NVAirStatus st, uint8_t sm, const std::string &err);

}

#endif
