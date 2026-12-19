//
// air_nir_bridge.hpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVAIR2NIR_AIR_NIR_BRIDGE_HPP
#define NVAIR2NIR_AIR_NIR_BRIDGE_HPP

#include "nvair_internal.hpp"

#include "compiler/nir/nir.h"
#include "nouveau/compiler/nak.h"
#include "../../nv_device_profile.h"

struct NVAirCompiler {
    struct nv_device_info dev;
    struct nak_compiler *nak;
    uint8_t matrix_k;
};

namespace nvair {

struct ResultHolder {
    NVAirShaderResult pub;
    std::vector<uint8_t> code;
    std::vector<uint8_t> rodata;
    std::string asm_str;
    std::string nir_str;
    std::shared_ptr<const CacheRecord> cached_rec;
};

struct LinkedAirUnit {
    std::string name;
    std::string entry_name;
    uint64_t function_id = 0;
    AirModule mod;
    NVAirCompileOptions opts {};
};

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
                                 ScratchLayoutInfo *out_scratch_layout = nullptr,
                                 uint8_t target_sm = 75u);

NVAirStatus nvair_validate_nir_for_nak(const nir_shader *nir,
                                       const struct nv_device_info *dev,
                                       bool post_lower,
                                       std::string &out_err,
                                       uint8_t matrix_k,
                                       bool *requires_matrix = nullptr);

NVAirStatus nvair_validate_qmd_for_nak(const struct nv_device_info *dev,
                                       const struct nak_shader_info *info,
                                       const struct nak_qmd_info *qmd_info,
                                       size_t qmd_size,
                                       std::string &out_err);

NVAirStatus nvair_validate_sph_for_nak(const struct nv_device_info *dev, const nir_shader *nir, std::string &out_err);

bool nvair_opt_compact_scratch(nir_shader *nir, ScratchLayoutInfo *layout);
bool nvair_opt_promote_scratch(nir_shader *nir, ScratchLayoutInfo *layout, bool allow_partial = true);
bool nvair_opt_promote_const_scratch_to_rodata(nir_shader *nir,
                                               ScratchLayoutInfo *layout,
                                               std::vector<uint8_t> *rodata);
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

    bool lower(nir_shader *nir, const NVAirReflection &refl);
    void apply(NVAirReflection &refl) const;
};

void nvair_opt_predicate_zero_loads(nir_shader *shader, const NVAirReflection &refl, const FixedCbufReads &reads);
bool nvair_opt_bounds_check_frag_global_loads(nir_shader *nir, size_t rodata_size = 0u);
void nvair_opt_conditional_accumulations(nir_shader *shader);
void nvair_opt_pipeline_tiles(nir_shader *shader);
void nvair_opt_strip_mine_loops(nir_shader *nir);
void nvair_mark_dont_unroll_barrier_loops(nir_shader *nir);
bool nvair_opt_safe_length_and_sfu_if(nir_shader *nir);
bool nir_has_loops(const nir_shader *nir);
void split_64bit_phis_to_u32(nir_shader *nir);
bool nvair_opt_fuse_dp4a(nir_shader *nir);
bool nvair_opt_canonicalize_disjoint_ior_addr(nir_shader *nir);
bool nvair_opt_fold_ldsm_movm(nir_shader *nir);
bool nvair_opt_fuse_hmma_m16(nir_shader *nir);
bool nvair_opt_fuse_hmma_k16(nir_shader *nir);
uint32_t nvair_opt_coalesce_ldsm(nir_shader *nir);
bool nvair_guard_zero_normalize(nir_shader *nir);

bool lower_nvair_sysval_intrin(nir_builder *b, nir_intrinsic_instr *intrin, void *cb_data);
ResultHolder *alloc_error_result(NVAirStatus st, uint8_t sm, const std::string &err);
mesa_shader_stage to_mesa_stage(NVAirStage stage);

}

#endif
