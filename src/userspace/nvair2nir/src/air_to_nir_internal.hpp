//
// air_to_nir_internal.hpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVAIR2NIR_AIR_TO_NIR_INTERNAL_HPP
#define NVAIR2NIR_AIR_TO_NIR_INTERNAL_HPP

#include "air_nir_bridge.hpp"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "util/half_float.h"
#include "util/ralloc.h"

namespace nvair {

constexpr uint32_t kAddrSpacePrivate = 0;
constexpr uint32_t kAddrSpaceDevice = NVAIR_ADDRESS_SPACE_DEVICE;
constexpr uint32_t kAddrSpaceConstant = NVAIR_ADDRESS_SPACE_CONSTANT;
constexpr uint32_t kAddrSpaceThreadgroup = NVAIR_ADDRESS_SPACE_THREADGROUP;
constexpr uint32_t kAddrSpaceGeneric = 4;
constexpr uint32_t kAddrSpaceRayData = 5;
constexpr uint32_t kAddrSpaceObjectPayload = 6;
constexpr uint32_t kAddrSpaceMesh = 7;
static inline bool is_32bit_addrspace(uint32_t as) {
    return as == kAddrSpaceThreadgroup ||
           as == kAddrSpacePrivate ||
           as == kAddrSpaceObjectPayload ||
           as == kAddrSpaceMesh;
}

mesa_shader_stage map_stage(NVAirStage st);
bool is_raytracing_intrinsic(std::string_view name);
unsigned normalize_nir_components(unsigned n);
bool is_handle_pointer_type(const AirModule &mod, uint32_t ty_id);
static inline ArgSemantic graphics_arg_semantic(const AirModule &mod, uint32_t type, const AirArgDesc *arg) {
    if (arg && arg->semantic != ArgSemantic::Unknown)
        return arg->semantic;
    if (type >= mod.types.size())
        return ArgSemantic::Unknown;
    const AirType &t = mod.types[type];
    if (t.kind != TypeKind::Pointer && t.kind != TypeKind::OpaquePointer)
        return ArgSemantic::Unknown;
    if (is_handle_pointer_type(mod, type))
        return t.addrspace == kAddrSpaceConstant ? ArgSemantic::Sampler : ArgSemantic::Texture;
    return t.addrspace == kAddrSpaceThreadgroup ? ArgSemantic::Threadgroup : ArgSemantic::Buffer;
}
unsigned scalar_bit_size(const AirModule &mod, uint32_t ty_id);
unsigned value_num_components(const AirModule &mod, uint32_t ty_id);
inline bool is_pointer_type(const AirModule &mod, uint32_t type) {
    return type < mod.types.size() &&
           (mod.types[type].kind == TypeKind::Pointer || mod.types[type].kind == TypeKind::OpaquePointer);
}

bool is_aggregate_type(const AirModule &mod, uint32_t ty_id);
uint32_t normalize_align_mul(uint32_t align, unsigned bit_size);
uint32_t effective_access_align(unsigned comps, unsigned bit_size, uint32_t align);
uint32_t align_for_byte_offset(uint32_t base_align, uint64_t byte_off);
constexpr size_t kMaxAggLeaves = 256u;
constexpr int kMaxAggregateDepth = 16;
void flatten_agg_leaves(const AirModule &mod,
                        uint32_t ty_id,
                        std::vector<uint32_t> &out_tys,
                        std::vector<uint64_t> *out_offs = nullptr,
                        uint64_t base_off = 0ULL,
                        int depth = 0);
size_t agg_leaf_count(const AirModule &mod, uint32_t ty_id, int depth = 0);
void agg_path_leaf_range(const AirModule &mod,
                         uint32_t root_ty,
                         const std::vector<uint32_t> &indices,
                         size_t &out_start,
                         size_t &out_count,
                         uint32_t &out_sub_ty);
const glsl_type *make_glsl_type(unsigned num_comps, unsigned bit_size, bool is_fp);
const glsl_type *air_type_to_glsl(const AirModule &mod, uint32_t ty_id);
const glsl_type *air_type_to_glsl_full(const AirModule &mod, uint32_t ty_id, int depth = 0);
nir_def *emit_ldc(
    nir_builder *b, unsigned comps, unsigned bit_size, uint32_t cbuf_idx, nir_def *byte_off, uint32_t align);
nir_def *emit_load_global(nir_builder *b,
                          unsigned comps,
                          unsigned bit_size,
                          nir_def *addr,
                          uint32_t align,
                          bool is_const,
                          bool is_coherent = false,
                          bool is_volatile = false);
void emit_store_global(
    nir_builder *b, nir_def *val, nir_def *addr, uint32_t align, bool is_coherent = false, bool is_volatile = false);
nir_def *emit_load_shared(
    nir_builder *b, unsigned comps, unsigned bit_size, nir_def *offset, uint32_t align, bool is_volatile = false);
void emit_store_shared(nir_builder *b, nir_def *val, nir_def *offset, uint32_t align, bool is_volatile = false);
nir_def *emit_load_task_payload(nir_builder *b, unsigned comps, unsigned bit_size, nir_def *offset, uint32_t align);
void emit_store_task_payload(nir_builder *b, nir_def *val, nir_def *offset, uint32_t align);
nir_def *emit_load_scratch(nir_builder *b, unsigned comps, unsigned bit_size, nir_def *offset, uint32_t align);
void emit_store_scratch(nir_builder *b, nir_def *val, nir_def *offset, uint32_t align);
nir_def *emit_atomic_cmpxchg_space(nir_builder *b, uint32_t aspace, nir_def *addr, nir_def *cmp, nir_def *newv);
nir_def *emit_atomic_cas_loop(nir_builder *b, uint32_t aspace, nir_def *addr, nir_def *rhs, int op_kind);
nir_def *emit_atomic_op_space(
    nir_builder *b, uint32_t aspace, nir_atomic_op aop, nir_def *addr, nir_def *val, uint8_t target_sm = 75u);
void emit_barrier(nir_builder *b,
                  mesa_scope exec_scope,
                  mesa_scope mem_scope,
                  nir_variable_mode mem_modes,
                  nir_memory_semantics sem = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL |
                                                                               NIR_MEMORY_MAKE_AVAILABLE |
                                                                               NIR_MEMORY_MAKE_VISIBLE));
void emit_demote(nir_builder *b);
nir_def *emit_shuffle(nir_builder *b, nir_intrinsic_op op, nir_def *val, nir_def *idx);
nir_def *resize_vec(nir_builder *b, nir_def *v, unsigned target_comps);
nir_def *coerce_bits(nir_builder *b, nir_def *v, unsigned target_bits, bool is_signed);
nir_def *coerce_for_var(nir_builder *b, nir_variable *var, nir_def *val);
void store_var_typed(nir_builder *b, nir_variable *var, nir_def *val);
nir_def *make_zero_def(nir_builder *b, const AirModule &mod, uint32_t ty_id);
NVAirInlineSampler decode_air_inline_sampler(uint64_t bits);

struct StageInRef {
    nir_variable *var = nullptr;
    uint32_t comp_offset = 0;
    const AirArgDesc *input = nullptr;
    TypeKind scalar = TypeKind::Void;
    unsigned integer_bits = 0;

    bool operator==(const StageInRef &) const = default;
    unsigned checked_components(const AirModule &mod, uint32_t type_id) const;
};

enum class AirTexCallOp : uint8_t {
    None = 0,
    Sample,
    SampleCompare,
    Gather,
    GatherCompare,
    GatherOffsets,
    GatherCompareOffsets,
    Read,
    Write,
    Atomic,
    Width,
    Height,
    Depth,
    ArraySize,
    Levels,
    Samples,
    QueryLod,
    GetNull,
    IsNull,
    Fence,
};

struct AirTexCallInfo {
    AirTexCallOp op = AirTexCallOp::None;
    enum class Atomic : uint8_t { Modify, Sub, Load, Store } atomic {};
    nir_atomic_op atomic_op = nir_atomic_op_iadd;
    enum glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D;
    bool is_array = false;
    bool is_ms = false;
    bool is_depth = false;
    bool is_grad = false;
    bool short_coords = false;
    nir_alu_type texel_type = nir_type_invalid;
};

bool parse_air_texture_call(const std::string &cname, AirTexCallInfo &out);

struct SharedRange {
    uint32_t offset = kInvalidId;
    uint32_t size = 0;
};

struct PointerFact {
    // Unvisited edges contribute no space. Generic denotes an unresolved or conflicting source.
    uint32_t space = kInvalidId;
    bool declared_readonly = false;
    bool readonly_texture_array = false;

    bool operator==(const PointerFact &) const = default;
};

struct PointerFacts {
    std::unordered_map<uint32_t, PointerFact> values;
    std::map<const AirInst *, std::map<const AirFunction *, PointerFacts>> calls;
};

struct OpenCLPointer {
    // Zero means no incoming origin has reached this value yet.
    uint32_t alignment = 0;
    uint32_t offset = 0;
    bool write_protected = false;
    bool event_list = false;

    bool operator==(const OpenCLPointer &) const = default;

    bool merge(const OpenCLPointer &other) {
        if (!other.alignment)
            return false;
        const auto before = *this;
        if (!alignment) {
            *this = other;
        } else {
            alignment = align_for_byte_offset(std::min(alignment, other.alignment), offset - other.offset);
            offset %= alignment;
            write_protected |= other.write_protected;
            event_list &= other.event_list;
        }
        return *this != before;
    }
};

struct OpenCLPointerFacts {
    std::unordered_map<uint32_t, OpenCLPointer> values;
    std::map<const AirInst *, OpenCLPointerFacts> calls;
};

struct AggLeafMeta {
    SharedRange shared;
    uint32_t known_align = 0;
    uint32_t max_align = 0;
    uint32_t tex_slot = kInvalidId;
    uint32_t samp_slot = kInvalidId;
    bool is_readonly = false;
    StageInRef stage_in {};
};

struct AggValue {
    std::vector<nir_def *> fields;
    std::vector<AggLeafMeta> meta;
};

constexpr uint32_t kDefaultPayloadBytes = 256u;
inline uint32_t payload_arg_bytes(const AirArgDesc *arg) {
    return arg && arg->elem_size ? arg->elem_size : kDefaultPayloadBytes;
}

#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
bool decode_const_gep(const AirModule &mod, const AirFunction &fn, const AirValue &v, uint32_t &base, uint64_t &offset);
bool evaluate_air_globals(const AirModule &mod,
                          const NVAirCompileOptions *opts,
                          std::unordered_map<uint32_t, std::vector<uint8_t>> &const_global_bytes,
                          std::unordered_set<uint32_t> &defined_func_const_globals,
                          std::unordered_set<uint32_t> *unresolved);

struct AirToNirConverter {
    const AirModule &mod;

    const AirEntryPoint &ep;

    const AirFunction &fn;

    const NVAirCompileOptions *opts;

    nir_shader *nir;

    nir_builder b;

    NVAirReflection &refl;

    std::string &err;

    bool multi_block = false;

    std::unordered_map<uint32_t, nir_def *> ssa_map;

    struct SharedMatrixTile {
        nir_def *base;
        uint32_t row_bytes;
        nir_def *left[4] {};
        nir_def *right[8] {};
    };
    std::unordered_map<nir_def *, SharedMatrixTile> shared_matrix_tiles;

    std::unordered_map<uint32_t, AggValue> agg_map;

    std::unordered_map<uint32_t, nir_variable *> cross_vars;

    std::unordered_map<uint32_t, uint32_t> cross_var_def_bb;

    std::unordered_map<uint32_t, std::vector<nir_variable *>> cross_agg_vars;

    std::unordered_map<uint32_t, std::vector<AggLeafMeta>> cross_agg_meta;

    std::unordered_map<uint32_t, uint32_t> ptr_addrspace;
    PointerFacts pointer_facts;

    std::unordered_map<uint32_t, uint32_t> ptr_known_align;

    std::unordered_map<uint32_t, uint32_t> ptr_max_align;

    std::unordered_map<uint32_t, const AirInst *> def_inst_map;

    std::unordered_set<uint32_t> readonly_ptrs;
    std::unordered_set<uint32_t> write_protected_ptrs;
    OpenCLPointerFacts *opencl_pointers = nullptr;
    std::unordered_set<nir_instr *> collectives;

    nir_if *last_load_guard = nullptr;

    struct HwCbufPtr {
        uint8_t bank = 0;
        uint32_t max_bytes = 0;
        uint32_t root_offset = 0;
    };

    std::unordered_map<uint32_t, HwCbufPtr> hw_cbuf_ptrs;

    std::unordered_map<uint32_t, uint32_t> handle_tex_slot;

    std::unordered_map<uint32_t, uint32_t> handle_samp_slot;

    std::unordered_map<uint32_t, nir_variable *> local_alloca_vars;

    struct ConstantTable {
        uint32_t offset;
        uint32_t length;
    };
    std::unordered_map<uint32_t, ConstantTable> constant_tables;
    std::unordered_set<uint32_t> escaped_allocas;

    struct AllocaStep {
        enum Kind : uint8_t { StructField = 0, ArrayConst = 1, ArrayDyn = 2 } kind = ArrayConst;
        uint32_t idx = 0;
    };

    struct AllocaPath {
        uint32_t root_alloca = kInvalidId;
        uint32_t cur_air_ty = kInvalidId;
        bool is_counted_array = false;
        std::vector<AllocaStep> steps;
    };

    std::unordered_map<uint32_t, AllocaPath> alloca_paths;

    std::unordered_map<uint32_t, const glsl_type *> promotable_alloca_types;

    std::unordered_set<uint32_t> lifetime_only_casts;

    std::map<std::pair<const AirModule *, uint32_t>, SharedRange> shared_globals;
    std::unordered_map<uint32_t, SharedRange> shared_ranges;
    std::unordered_map<nir_def *, nir_def *> shared_displacements;
    nir_variable *shared_capacity = nullptr;
    bool dynamic_shared = false;
    SharedRange shared_global(uint32_t gid);
    SharedRange shared_range(uint32_t vid);
    nir_def *shared_condition(uint32_t vid, nir_def *&addr, nir_def *bytes, bool whole);
    nir_if *begin_shared(uint32_t vid, nir_def *&addr, uint64_t bytes, bool whole = false);
    nir_def *end_shared(nir_if *guard, nir_def *value = nullptr);

    std::map<std::pair<uint32_t, uint32_t>, nir_variable *> out_vars;

    // Presence marks an opaque input carrier. A null variable means its binding is unresolved.
    std::unordered_map<uint32_t, StageInRef> stage_in_vars;
    std::unordered_map<uint32_t, uint32_t> pointer_reload_sources;
    // Bit indices follow the same flattened leaf order as AggValue::meta.
    using StageFields = std::bitset<kMaxAggLeaves>;
    std::unordered_map<uint32_t, StageFields> stage_aggregate_fields;

    NVAirStatus fatal_status = NVAIR_OK;

    uint8_t target_sm = 75u;

    ScratchLayoutInfo *scratch_layout = nullptr;

    std::unordered_map<uint32_t, uint64_t> scratch_ptr_mask;
    uint64_t scratch_mask(uint32_t vid);

    struct OversizedAggSlot {
        uint32_t scratch_off = 0;
        uint32_t byte_size = 0;
        uint32_t type_id = kInvalidId;

        // Extracted subobjects can start inside a packed parent.
        uint32_t alignment() const { return align_for_byte_offset(alignof(uint32_t), scratch_off); }
    };

    std::unordered_map<uint32_t, OversizedAggSlot> oversized_agg_slots;

    bool is_bfloat_type(uint32_t ty_id) const {
        if (ty_id >= mod.types.size()) {
            return false;
        }
        const AirType &t = mod.types[ty_id];
        const uint32_t et = (t.kind == TypeKind::Vector) ? t.elem_type : ty_id;
        return et < mod.types.size() && mod.types[et].kind == TypeKind::BFloat;
    }

    nir_def *bf16_to_f32(nir_def *v16) { return nir_ishl_imm(&b, nir_u2u32(&b, v16), 16); }

    nir_def *f32_to_bf16(nir_def *v32) {
        nir_def *is_nan = nir_fneu(&b, v32, v32);
        nir_def *hi16 = nir_u2u16(&b, nir_ushr_imm(&b, v32, 16));
        nir_def *qnan = nir_ior_imm(&b, hi16, 1u << 6);
        nir_def *lsb = nir_iand_imm(&b, nir_ushr_imm(&b, v32, 16), 1u);
        nir_def *rounded = nir_iadd(&b, v32, nir_iadd_imm(&b, lsb, INT16_MAX));
        nir_def *rne = nir_u2u16(&b, nir_ushr_imm(&b, rounded, 16));
        return nir_bcsel(&b, is_nan, qnan, rne);
    }

    void emit_atomic_ordering_pre_barrier(uint32_t ordering, uint32_t aspace) {
        if (ordering < kRelease) {
            return;
        }
        const bool is_tg = (aspace == kAddrSpaceThreadgroup || aspace == kAddrSpaceObjectPayload);
        const mesa_scope sc = is_tg ? SCOPE_WORKGROUP : SCOPE_DEVICE;
        const nir_variable_mode mode =
            (aspace == kAddrSpaceObjectPayload)
                ? nir_var_mem_task_payload
                : (aspace == kAddrSpaceThreadgroup ? nir_var_mem_shared : nir_var_mem_global);
        emit_barrier(&b,
                     SCOPE_NONE,
                     sc,
                     mode,
                     static_cast<nir_memory_semantics>(NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE));
    }

    void emit_atomic_ordering_post_barrier(uint32_t ordering, uint32_t aspace) {
        if (ordering != kAcquire && ordering != kAcquireRelease && ordering != kSequentiallyConsistent) {
            return;
        }
        const bool is_tg = (aspace == kAddrSpaceThreadgroup || aspace == kAddrSpaceObjectPayload);
        const mesa_scope sc = is_tg ? SCOPE_WORKGROUP : SCOPE_DEVICE;
        const nir_variable_mode mode =
            (aspace == kAddrSpaceObjectPayload)
                ? nir_var_mem_task_payload
                : (aspace == kAddrSpaceThreadgroup ? nir_var_mem_shared : nir_var_mem_global);
        emit_barrier(
            &b, SCOPE_NONE, sc, mode, static_cast<nir_memory_semantics>(NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE));
    }

    uint32_t alloc_scratch(uint64_t element_size,
                           uint64_t count = 1,
                           uint64_t align = alignof(uint32_t),
                           uint32_t alloca_id = kInvalidId);

    void emit_mem_copy_loop(uint32_t dst_aspace,
                            nir_def *dst_base,
                            uint32_t dst_align,
                            uint32_t src_aspace,
                            nir_def *src_base,
                            uint32_t src_align,
                            bool src_is_ro,
                            bool src_is_hw_cbuf,
                            uint8_t src_cbuf_bank,
                            uint32_t total_bytes,
                            bool src_volatile = false,
                            bool dst_volatile = false,
                            nir_def *readable = nullptr);
    void mark_scratch_regions_dynamic(uint64_t mask) {
        if (!scratch_layout) {
            return;
        }
        while (mask != 0ULL) {
            const unsigned idx = static_cast<unsigned>(__builtin_ctzll(mask));
            if (idx < scratch_layout->regions.size()) {
                scratch_layout->regions[idx].ever_dynamic = true;
            }
            mask &= mask - 1ULL;
        }
    }

    void mark_scratch_untracked() {
        if (scratch_layout) {
            scratch_layout->has_untracked_ptr = true;
        }
    }

    void mark_dynamic_scratch_access(uint32_t vid) {
        const auto it = scratch_ptr_mask.find(vid);
        if (it != scratch_ptr_mask.end() && it->second)
            mark_scratch_regions_dynamic(it->second);
        else
            mark_scratch_untracked();
    }

    std::unordered_map<uint32_t, std::vector<uint8_t>> const_global_bytes;

    std::unordered_set<uint32_t> defined_func_const_globals;

    std::unordered_set<nir_def *> unavailable_values;

    nir_def *unavailable_input(unsigned components, unsigned bits) {
        // A live register must survive specialization. NIR can discard undef inputs at a branch or phi.
        auto *reg = nir_decl_reg(&b, components, bits, 0);
        unavailable_values.insert(reg);
        return nir_load_reg(&b, reg);
    }

    std::unordered_map<uint32_t, uint32_t> const_global_rodata_offsets;

    std::vector<uint8_t> *rodata_pool = nullptr;

    struct ConstGlobalPtr {
        uint32_t root_gid = kInvalidId;
        uint64_t static_byte_off = 0;
        bool is_static = true;
    };

    std::unordered_map<uint32_t, ConstGlobalPtr> const_global_ptrs;

    bool is_inlined = false;

    const AirToNirConverter *inline_caller = nullptr;
    const AirInst *inline_call = nullptr;

    uint32_t inline_depth = 0;

    const std::vector<LinkedAirUnit> *linked_units = nullptr;

    nir_variable *inline_ret_var = nullptr;

    std::vector<nir_variable *> inline_ret_agg_vars;

    nir_def *inline_ret_def = nullptr;

    AggValue inline_ret_agg;

    bool inline_has_ret_agg = false;

    AggLeafMeta inline_ret_meta;

    bool inline_has_ret_meta = false;

    std::vector<AggLeafMeta> inline_ret_agg_meta;

    AirToNirConverter(const AirModule &m,
                      const AirEntryPoint &e,
                      const AirFunction &f,
                      const NVAirCompileOptions *o,
                      nir_shader *s,
                      nir_function_impl *impl,
                      NVAirReflection &r,
                      std::string &er)
        : mod(m), ep(e), fn(f), opts(o), nir(s), b(nir_builder_create(impl)), refl(r), err(er) {
        b.cursor = nir_after_block(nir_start_block(impl));
        multi_block = fn.blocks.size() > 1;
    }

    nir_def *bytes_to_nir_imm(const uint8_t *src, size_t src_sz, unsigned comps, unsigned bits) {
        nir_const_value cv[16] {};
        const unsigned n = std::min<unsigned>(comps, 16u);
        const size_t ebytes = (bits == 1) ? 1u : (bits / 8u);
        for (unsigned c = 0; c < n; ++c) {
            uint64_t raw = 0;
            const size_t off = static_cast<size_t>(c) * ebytes;
            if (off < src_sz && ebytes <= 8u) {
                std::memcpy(&raw, src + off, std::min<size_t>(ebytes, src_sz - off));
            }
            if (bits == 1)
                cv[c].b = (raw != 0);
            else if (bits == 8)
                cv[c].u8 = static_cast<uint8_t>(raw);
            else if (bits == 16)
                cv[c].u16 = static_cast<uint16_t>(raw);
            else if (bits == 32)
                cv[c].u32 = static_cast<uint32_t>(raw);
            else
                cv[c].u64 = raw;
        }
        return nir_build_imm(&b, n, bits, cv);
    }

    void init_and_eval_const_globals();
    nir_def *ensure_const_global_backing(uint32_t gid);
    nir_def *const_global_address(uint32_t vid, const ConstGlobalPtr &ptr);
    uint32_t get_ptr_space(uint32_t vid) const;
    bool check_memory_access(uint32_t vid, bool write);
    OpenCLPointer opencl_pointer(uint32_t vid) const;
    bool opencl_event_type(uint32_t type) const;
    bool valid_opencl_access(const AirInst &inst, unsigned arg, unsigned bytes, bool write) const;
    bool validate_collectives();
    nir_def *materialize_const(const AirValue &v);
    nir_def *lookup_function_constant(uint32_t fc_index, uint32_t elem_ty);
    nir_def *function_constant_defined(const AirInst &inst, const std::unordered_set<uint32_t> &defined);
    void reject_stage_input() {
        err = "invalid or unresolved fragment input address";
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
    }

    nir_def *get_val(uint32_t vid) {
        if (stage_in_vars.count(vid)) {
            reject_stage_input();
            return nir_undef(&b, 1, 32);
        }
        auto it = ssa_map.find(vid);
        if (it != ssa_map.end() && it->second) {
            return it->second;
        }
        auto vit = cross_vars.find(vid);
        if (vit != cross_vars.end()) {
            return nir_load_var(&b, vit->second);
        }
        const AirValue *v = get_value(mod, &fn, vid);
        if (!v) {
            return nir_imm_int(&b, 0);
        }
        return materialize_const(*v);
    }

    // Inline arguments, returns and aggregate fields transport the binding separately from the NIR value.
    nir_def *get_carried_val(uint32_t vid) {
        auto it = stage_in_vars.find(vid);
        if (it == stage_in_vars.end() || !it->second.var)
            return get_val(vid);
        const auto *v = get_value(mod, &fn, vid);
        return nir_undef(&b, 1, scalar_bit_size(mod, v ? v->type_id : kInvalidId));
    }

    AggLeafMeta capture_leaf_meta(uint32_t vid);
    void apply_leaf_meta(uint32_t vid, const AggLeafMeta &m) {
        if (m.shared.offset != kInvalidId)
            shared_ranges[vid] = m.shared;
        if (m.known_align > 0u) {
            ptr_known_align[vid] = m.known_align;
        }
        if (m.max_align > 0u) {
            ptr_max_align[vid] = m.max_align;
        }
        if (m.is_readonly) {
            readonly_ptrs.insert(vid);
        }
        if (m.tex_slot != kInvalidId) {
            handle_tex_slot[vid] = m.tex_slot;
        }
        if (m.samp_slot != kInvalidId) {
            handle_samp_slot[vid] = m.samp_slot;
        }
        if (m.stage_in.var) {
            stage_in_vars[vid] = m.stage_in;
        }
    }

    static AggLeafMeta merge_leaf_meta(const AggLeafMeta &a, const AggLeafMeta &b_meta) {
        AggLeafMeta out;
        if (a.shared.offset == b_meta.shared.offset)
            out.shared = a.shared;
        out.is_readonly = a.is_readonly && b_meta.is_readonly;
        out.known_align = std::min(a.known_align, b_meta.known_align);
        const uint32_t ma = a.max_align ? a.max_align : 16u;
        const uint32_t mb = b_meta.max_align ? b_meta.max_align : 16u;
        const uint32_t mm = std::min(ma, mb);
        out.max_align = (mm < 16u) ? mm : 0u;
        if (a.tex_slot == b_meta.tex_slot) {
            out.tex_slot = a.tex_slot;
        }
        if (a.samp_slot == b_meta.samp_slot) {
            out.samp_slot = a.samp_slot;
        }
        if (a.stage_in == b_meta.stage_in)
            out.stage_in = a.stage_in;
        return out;
    }

    static void merge_aggregate_meta(std::vector<AggLeafMeta> &out, const std::vector<AggLeafMeta> &incoming) {
        if (out.empty()) {
            out = incoming;
            return;
        }
        for (size_t i = 0; i < out.size() && i < incoming.size(); ++i)
            out[i] = merge_leaf_meta(out[i], incoming[i]);
    }

    static uint32_t pow2_factor_u64(uint64_t v);
    uint32_t get_ptr_max_align(uint32_t vid, int depth = 0) const;
    uint32_t compute_min_shift_amount(uint32_t vid, int depth) const;
    uint32_t compute_int_align_rec(uint32_t vid, int depth, std::unordered_set<uint32_t> &visited) const;
    uint32_t compute_int_align(uint32_t vid, int depth = 0) const;
    bool int_derives_from_ptrtoint(uint32_t vid, int depth = 0) const;
    uint32_t gep_offset_alignment(const AirInst &inst, uint32_t *constant = nullptr) const;
    bool propagate_gep_alignment(const AirInst &inst);
    uint32_t get_known_ptr_align(uint32_t vid, int depth = 0) const;
    void materialize_const_agg(const AirValue *v, uint32_t ty_id, AggValue &out, int depth = 0);
    OversizedAggSlot allocate_scratch_agg(uint32_t type);
    AggValue load_scratch_agg(uint32_t type, uint32_t offset);
    AggValue get_agg_val(uint32_t vid);
    void bind_val(uint32_t vid, nir_def *def) {
        if (!multi_block) {
            ssa_map[vid] = def;
            return;
        }
        auto vit = cross_vars.find(vid);
        if (vit != cross_vars.end()) {
            store_var_typed(&b, vit->second, def);
        } else {
            ssa_map[vid] = def;
        }
    }

    void bind_agg(uint32_t vid, const AggValue &av) {
        if (!multi_block) {
            agg_map[vid] = av;
            return;
        }
        auto vit = cross_agg_vars.find(vid);
        if (vit != cross_agg_vars.end()) {
            for (size_t i = 0; i < av.fields.size() && i < vit->second.size(); ++i) {
                store_var_typed(&b, vit->second[i], av.fields[i]);
            }
            if (!av.meta.empty()) {
                cross_agg_meta[vid] = av.meta;
            }
        } else {
            agg_map[vid] = av;
        }
    }

    void create_cross_var_with_shape(uint32_t vid, unsigned comps, unsigned bits, bool is_fp) {
        if (cross_vars.count(vid)) {
            return;
        }
        const unsigned n = normalize_nir_components(comps);
        nir_variable *v = nir_local_variable_create(b.impl, make_glsl_type(n, bits, is_fp), "ssa_tmp");
        nir_const_value cv[16] {};
        nir_def *z = nir_build_imm(&b, n, bits, cv);
        store_var_typed(&b, v, z);
        cross_vars[vid] = v;
    }

    void create_cross_var(uint32_t vid,
                          uint32_t ty_id,
                          bool init_zero = true,
                          std::vector<std::pair<nir_variable *, uint32_t>> *deferred_zero = nullptr);
    static bool is_known_readonly_decl_name(const std::string &cn);
    bool fn_may_write_global_memory(const AirFunction &cur_fn,
                                    const std::unordered_map<uint32_t, uint32_t> &seed_aspaces,
                                    std::unordered_set<uint32_t> &active_fns,
                                    int depth,
                                    std::vector<uint32_t> *destinations = nullptr) const;
    void analyze_disjoint_buffers();
    bool fn_param_may_be_written_or_escape(const AirFunction &cur_fn,
                                           uint32_t root_vid,
                                           std::unordered_set<uint64_t> &active_pairs,
                                           int depth,
                                           bool *ordered_read = nullptr) const;
    struct HwCbufCand {
        uint32_t arg_vid = kInvalidId;
        uint32_t slot = 0;
        uint64_t max_end = 0;
        bool disqualified = false;
        bool resource_array = false;
    };

    struct HwCbufDerived {
        size_t cand_idx = 0;
        uint64_t max_off = 0;
    };

    void analyze_hw_cbuf_fn(const AirFunction &cur_fn,
                            std::unordered_map<uint32_t, HwCbufDerived> &ptrs,
                            std::vector<HwCbufCand> &cands,
                            std::unordered_set<uint64_t> &active_stack,
                            std::unordered_map<uint64_t, uint64_t> &visited_max_off,
                            int depth) const;
    void analyze_hw_cbuf_args(const std::unordered_map<uint32_t, const AirArgDesc *> &by_arg);
    void populate_entry_args();
    nir_variable *get_or_create_output_var(uint32_t out_idx, uint32_t val_ty, uint32_t element = 0);
    void reflect_output(const nir_variable *v, uint32_t user, const char *attribute);
    void emit_return_outputs(const AirInst &inst);
    enum FastMathFlag : uint32_t {
        Fast = 1u << 0,
        NoNaNs = 1u << 1,
        NoInfs = 1u << 2,
        NoSignedZeros = 1u << 3,
        AllowReciprocal = 1u << 4,
        AllowContract = 1u << 5,
        AllowReassoc = 1u << 7,
    };
    static uint32_t air_fmf_to_nir_fp_ctrl(uint32_t fmf) {
        if ((fmf & Fast) != 0u) {
            return nir_fp_fast_math;
        }
        uint32_t ctrl = 0u;
        if ((fmf & NoSignedZeros) == 0u)
            ctrl |= nir_fp_preserve_signed_zero;
        if ((fmf & NoInfs) == 0u)
            ctrl |= nir_fp_preserve_inf;
        if ((fmf & NoNaNs) == 0u)
            ctrl |= nir_fp_preserve_nan;
        if ((fmf & AllowContract) == 0u)
            ctrl |= nir_fp_no_contract | nir_fp_no_transform;
        if ((fmf & AllowReassoc) == 0u)
            ctrl |= nir_fp_no_reassoc | nir_fp_no_transform;
        if ((fmf & AllowReciprocal) == 0u)
            ctrl |= nir_fp_no_transform;
        return ctrl;
    }

    nir_def *lower_binop(BinOpKind op, nir_def *lhs, nir_def *rhs, uint32_t fmf = 0u);
    nir_def *divide(nir_def *num, nir_def *den, bool reciprocal = false);
    nir_def *convert_float_width(nir_def *src, unsigned bits);
    nir_def *lower_cast(CastKind ck, nir_def *src, uint32_t dst_ty, uint32_t src_ty = kInvalidId);
    nir_def *lower_cmp(uint32_t pred, bool is_fcmp, nir_def *lhs, nir_def *rhs);
    bool resolve_const_global_ptr(uint32_t vid, ConstGlobalPtr &out) const;
    nir_def *lower_gep(const AirInst &inst);
    void lower_texture_call(const AirInst &inst, const std::string &cname, const AirTexCallInfo &tc);
    nir_intrinsic_op interpolation_op(const AirInst &inst, std::string_view name, const StageInRef &ref) const;
    nir_def *patch_ids = nullptr;
    nir_def *patch_index(nir_def *index, uint32_t address_offset, uint32_t count_offset, uint32_t bytes);
    nir_def *load_stage_index(nir_def *index, nir_def *base, nir_def *count, unsigned bytes);
    nir_def *grid_attribute_index(const NVAirStageAttribute &attr);
    nir_def *fetch_attribute(const AirArgDesc &field, uint32_t type, nir_def *point);
    bool lower_graphics_call(const AirInst &inst, const std::string &cname);
    void emit_inline_return(const AirInst &inst);
    static std::string strip_visible_fn_suffix(const std::string &name);
    struct IndirectReturn {
        std::optional<AggLeafMeta> scalar;
        std::vector<AggLeafMeta> aggregate;
    };
    static constexpr uint32_t kMaxInlineDepth = 16;
    struct IndirectCand {
        uint32_t id;
        uint32_t alt_id;
        const AirModule *cmod;
        const AirFunction *cfn;
        const NVAirCompileOptions *copts;
        const AirInst *call;
        const AirEntryPoint *callback = nullptr;
    };
    void inline_intersection(const IndirectCand &candidate,
                             nir_def *table,
                             nir_variable *flags,
                             nir_variable *distance,
                             std::vector<nir_def *> args);
    std::vector<IndirectCand> indirect_candidates(const AirInst &inst) const;
    void inline_resolved_callee(const AirInst &inst,
                                const AirModule &callee_mod,
                                const AirFunction &callee,
                                const NVAirCompileOptions *callee_opts,
                                nir_variable *ext_ret_var,
                                const std::vector<nir_variable *> *ext_ret_agg_vars,
                                const std::vector<nir_def *> *pre_args = nullptr,
                                const std::vector<AggValue> *pre_agg_args = nullptr,
                                IndirectReturn *merged = nullptr);
    static bool air_type_shape_compatible(const AirModule &mod_a, uint32_t ty_a, const AirModule &mod_b, uint32_t ty_b);
    bool callee_matches_call(const AirInst &inst, const AirModule &callee_mod, const AirFunction &callee) const;
    bool try_lower_indirect_call(const AirInst &inst);
    struct InlineTarget {
        const AirModule *module;
        const AirFunction *function;
        const NVAirCompileOptions *options;
    };
    InlineTarget resolve_module_call(const std::string &cname, InlineTarget caller = InlineTarget {}) const;
    void allocate_intersection_query(const AirInst &inst, InlineTarget init);
    void bind_stage_arguments(const AirInst &inst, AirToNirConverter &sub) const;
    const NVAirBinding *direct_buffer_binding(uint32_t id) const;
    nir_def *icb_buffer_bytes(uint32_t id, nir_def *address);

    nir_def *lower_collective(const AirInst &inst, std::string_view name, bool quad);

    void lower_simdgroup_matrix_call(const AirInst &inst, const std::string &cname);
    void lower_memory_call(const AirInst &inst, bool fill, bool move);
    nir_def *dispatch_size();
    nir_def *group_position();
    nir_def *global_position();
    nir_def *opencl_channel(uint32_t handle, bool order);
    bool lower_integer_call(const AirInst &inst, const std::string &name);
    bool lower_opencl_vector(const AirInst &inst, const std::string &name);
    bool lower_opencl_copy(const AirInst &inst, std::string_view name);
    bool lower_opencl_call(const AirInst &inst, const std::string &name);
    bool readonly_call_argument(const AirInst &inst, uint32_t index) const;
    bool check_call_output(const AirInst &inst, uint32_t index);
    void lower_call(const AirInst &inst);
    void lower_math_call(const AirInst &inst, const std::string &cname);
    void store_value(
        uint32_t ptr_vid, nir_def *val, uint32_t alignment = 0, uint32_t ordering = 0, bool is_vol = false);
    void lower_instruction(const AirInst &inst);
    void emit_phi_edge_copies(uint32_t from_bb, uint32_t to_bb);
    void emit_block_body(uint32_t bi, nir_variable *pc_var, nir_variable *done_var);
    bool is_inlineable_terminal_block(uint32_t bb) const;
    void emit_terminal_jump(InstOp op);
    void emit_inlined_terminal_block(uint32_t from_bb, uint32_t exit_bb);
    void emit_structured_jump(uint32_t from_bb,
                              uint32_t target_bb,
                              uint32_t loop_header,
                              uint32_t loop_last_bb,
                              uint32_t range_lo,
                              uint32_t range_hi,
                              const std::vector<int> &pos_of,
                              nir_variable *pc_var);
    void emit_structured_block(uint32_t bi,
                               uint32_t loop_header,
                               uint32_t loop_last_bb,
                               uint32_t range_lo,
                               uint32_t range_hi,
                               const std::vector<int> &pos_of,
                               nir_variable *pc_var,
                               bool skip_terminator);
    void emit_structured_range(uint32_t lo,
                               uint32_t hi,
                               uint32_t loop_header,
                               uint32_t loop_lo,
                               uint32_t loop_hi,
                               const std::vector<uint32_t> &order,
                               const std::vector<int> &pos_of,
                               const std::vector<std::vector<uint32_t>> &succ,
                               const std::vector<std::vector<uint32_t>> &pred,
                               const std::unordered_map<uint32_t, uint32_t> &loop_end_pos,
                               const std::vector<std::vector<nir_variable *>> &block_cross_vars,
                               nir_variable *pc_var);
    bool try_emit_structured_cfg(nir_variable *pc_var);
    void emit_dispatch_tree(nir_def *pc, uint32_t lo, uint32_t hi, nir_variable *pc_var, nir_variable *done_var);
    nir_deref_instr *materialize_alloca_deref(const AllocaPath &path) {
        auto vit = local_alloca_vars.find(path.root_alloca);
        if (vit == local_alloca_vars.end() || !vit->second) {
            return nullptr;
        }
        nir_deref_instr *d = nir_build_deref_var(&b, vit->second);
        for (const auto &step : path.steps) {
            if (step.kind == AllocaStep::StructField) {
                d = nir_build_deref_struct(&b, d, step.idx);
            } else if (step.kind == AllocaStep::ArrayConst) {
                d = nir_build_deref_array_imm(&b, d, step.idx);
            } else {
                nir_def *iv = coerce_bits(&b, get_val(step.idx), 32, false);
                d = nir_build_deref_array(&b, d, iv);
            }
        }
        return d;
    }

    void load_alloca_agg(nir_deref_instr *d, uint32_t ty_id, AggValue &out) {
        if (ty_id < mod.types.size()) {
            const AirType &t = mod.types[ty_id];
            if (t.kind == TypeKind::Struct) {
                for (uint32_t i = 0u; i < t.fields.size(); ++i) {
                    load_alloca_agg(nir_build_deref_struct(&b, d, i), t.fields[i], out);
                }
                return;
            }
            if (t.kind == TypeKind::Array) {
                for (uint32_t i = 0u; i < t.num_elems; ++i) {
                    load_alloca_agg(nir_build_deref_array_imm(&b, d, i), t.elem_type, out);
                }
                return;
            }
        }
        out.fields.push_back(nir_load_deref(&b, d));
    }

    void store_alloca_agg(nir_deref_instr *d, uint32_t ty_id, const AggValue &av, size_t &cursor);
    void find_escaped_allocas(bool analyze_spills = false);
    bool uses_opencl_pointers() const;
    void propagate_opencl_pointers();
    void promote_constant_tables();
    void propagate_pointer_spills();
    StageInRef stage_input_alias(const AirInst &inst) const;
    bool stage_call_result(const AirInst &inst, StageFields &fields) const;
    bool propagate_stage_inputs(StageFields *returned = nullptr);
    void initialize_pointer_provenance();
    void propagate_pointer_provenance();
    void run_body();
    NVAirStatus run() {
        OpenCLPointerFacts pointers;
        if (opts && opts->opencl_mode && uses_opencl_pointers())
            opencl_pointers = &pointers;
        const bool ordered = nir->info.stage == MESA_SHADER_FRAGMENT &&
                             std::any_of(ep.args.begin(), ep.args.end(), [](const AirArgDesc &arg) {
                                 return !arg.disabled && arg.raster_order_group;
                             });
        if (ordered && opts && opts->fragment_interlock)
            nir->info.fs.pixel_interlock_ordered = true;
        run_body();
        opencl_pointers = nullptr;
        if (fatal_status != NVAIR_OK) {
            return fatal_status;
        }

        if (shared_capacity) {
            b.cursor = nir_before_impl(b.impl);
            nir_store_var(&b, shared_capacity, nir_imm_int(&b, nir->info.shared_size), 1);
        }
        if (nir->info.stage == MESA_SHADER_FRAGMENT || nir->info.stage == MESA_SHADER_COMPUTE) {
            nir_lower_returns(nir);
        }
        nir_split_struct_vars(nir, nir_var_function_temp);
        nir_split_array_vars(nir, nir_var_function_temp);
        nir_shrink_vec_array_vars(nir, nir_var_function_temp);
        nir_opt_copy_prop_vars(nir);
        nir_opt_dead_write_vars(nir);
        nir_lower_vars_to_ssa(nir);
        if (!collectives.empty() && !validate_collectives()) {
            err = "Nonuniform OpenCL work-group collective";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
        for (;;) {
            bool progress = false;
            progress |= nir_opt_copy_prop(nir);
            progress |= nir_opt_constant_folding(nir);
            // A linked callback can specialize away inputs even when the entry module has no constants.
            if (nir->info.shared_size || !mod.func_const_globals.empty() || !unavailable_values.empty()) {
                progress |= nir_opt_remove_phis(nir);
                progress |= nir_opt_algebraic(nir);
            }
            if (nvair_can_bound_shared(nir)) {
                const nir_opt_uub_options options {};
                progress |= nir_opt_uub(nir, &options);
            }
            progress |= nir_opt_dce(nir);
            progress |= nir_opt_dead_cf(nir);
            if (!progress) {
                break;
            }
        }
        if (!dynamic_shared)
            nvair_guard_shared(nir);
        if (!unavailable_values.empty()) {
            nir_foreach_block(block, b.impl) {
                nir_foreach_instr(instr, block) {
                    if (instr->type == nir_instr_type_intrinsic &&
                        nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_decl_reg &&
                        unavailable_values.count(&nir_instr_as_intrinsic(instr)->def)) {
                        err = "Live disabled argument, sparse residency query or unsupported intersection callback";
                        return NVAIR_ERR_UNSUPPORTED_IR;
                    }
                }
            }
        }
        nir_shader_gather_info(nir, b.impl);
        if (nir->info.stage == MESA_SHADER_FRAGMENT) {
            if (nir->info.fs.uses_fbfetch_output) {
                err = "Live framebuffer fetch is unsupported";
                return NVAIR_ERR_UNSUPPORTED_IR;
            }
            // Color exports are ordered by the ROP. Even a different argument can alias an ordered read.
            if (ordered && nir->info.writes_memory && !nir->info.fs.pixel_interlock_ordered) {
                err = "Fragment raster order groups require an interlock";
                return NVAIR_ERR_UNSUPPORTED_IR;
            }
        }
        return NVAIR_OK;
    }
};

}

#endif
