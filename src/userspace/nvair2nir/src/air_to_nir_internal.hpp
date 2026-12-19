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
#include <cmath>
#include <cstring>
#include <functional>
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
constexpr uint32_t kAddrSpaceDevice = 1;
constexpr uint32_t kAddrSpaceConstant = 2;
constexpr uint32_t kAddrSpaceThreadgroup = 3;
constexpr uint32_t kAddrSpaceObjectPayload = 6;
constexpr uint32_t kAddrSpaceMesh = 7;
static inline bool is_32bit_addrspace(uint32_t as) {
    return as == kAddrSpaceThreadgroup ||
           as == kAddrSpacePrivate ||
           as == kAddrSpaceObjectPayload ||
           as == kAddrSpaceMesh;
}

mesa_shader_stage map_stage(NVAirStage st);
unsigned normalize_nir_components(unsigned n);
bool is_handle_pointer_type(const AirModule &mod, uint32_t ty_id);
unsigned scalar_bit_size(const AirModule &mod, uint32_t ty_id);
unsigned value_num_components(const AirModule &mod, uint32_t ty_id);
bool is_float_type(const AirModule &mod, uint32_t ty_id);
bool is_aggregate_type(const AirModule &mod, uint32_t ty_id);
uint32_t normalize_align_mul(uint32_t align, unsigned bit_size);
uint32_t effective_access_align(unsigned comps, unsigned bit_size, uint32_t align);
uint32_t align_for_byte_offset(uint32_t base_align, uint64_t byte_off);
constexpr size_t kMaxAggLeaves = 256u;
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
nir_def *emit_subgroup_scan_reduce(nir_builder *b, nir_intrinsic_op op, nir_op red_op, nir_def *src);
nir_def *emit_shuffle(nir_builder *b, nir_intrinsic_op op, nir_def *val, nir_def *idx);
nir_def *resize_vec(nir_builder *b, nir_def *v, unsigned target_comps);
nir_def *coerce_bits(nir_builder *b, nir_def *v, unsigned target_bits, bool is_signed);
nir_def *coerce_for_var(nir_builder *b, nir_variable *var, nir_def *val);
void store_var_typed(nir_builder *b, nir_variable *var, nir_def *val);
nir_def *make_zero_def(nir_builder *b, const AirModule &mod, uint32_t ty_id);
float fp16_to_f32(uint16_t h);
NVAirInlineSampler decode_air_inline_sampler(uint64_t bits);

struct StageInRef {
    nir_variable *var = nullptr;
    uint32_t comp_offset = 0;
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
    QueryDim,
    QueryLod,
};

struct AirTexCallInfo {
    AirTexCallOp op = AirTexCallOp::None;
    enum glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D;
    bool is_array = false;
    bool is_ms = false;
    bool is_depth = false;
    bool is_grad = false;
};

bool parse_air_texture_call(const std::string &cname, AirTexCallInfo &out);

struct AggLeafMeta {
    uint32_t addrspace = 0;
    uint32_t known_align = 0;
    uint32_t max_align = 0;
    uint32_t tex_slot = kInvalidId;
    uint32_t samp_slot = kInvalidId;
    bool has_addrspace = false;
    bool is_readonly = false;
    bool is_root_handle_array = false;
    bool root_handle_array_is_sampler = false;
    StageInRef stage_in {};
};

struct AggValue {
    std::vector<nir_def *> fields;
    std::vector<AggLeafMeta> meta;
};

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

    struct InvTrigOrigin {
        enum Kind : uint8_t { Acos = 0, Asin = 1, Atan2 = 2 } kind = Acos;
        nir_block *def_block = nullptr;
        nir_def *a = nullptr;
        nir_def *b = nullptr;
    };
    std::unordered_map<nir_def *, InvTrigOrigin> inv_trig_origins;
    struct InvTrigScKey {
        nir_def *base;
        int k;
        bool operator==(const InvTrigScKey &o) const { return base == o.base && k == o.k; }
    };
    struct InvTrigScKeyHash {
        size_t operator()(const InvTrigScKey &x) const {
            return std::hash<const void *>()(x.base) ^ (static_cast<size_t>(x.k) * 0x9e3779b9u);
        }
    };
    std::unordered_map<InvTrigScKey, std::pair<nir_def *, nir_def *>, InvTrigScKeyHash> inv_trig_sc_cache;
    std::unordered_map<nir_variable *, std::pair<nir_block *, nir_def *>> local_var_last_def;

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

    std::unordered_map<uint32_t, uint32_t> ptr_known_align;

    std::unordered_map<uint32_t, uint32_t> ptr_max_align;

    std::unordered_map<uint32_t, const AirInst *> def_inst_map;

    std::unordered_set<uint32_t> readonly_ptrs;

    nir_if *last_load_guard = nullptr;

    struct HwCbufPtr {
        uint8_t bank = 0;
        uint32_t max_bytes = 0;
    };

    std::unordered_map<uint32_t, HwCbufPtr> hw_cbuf_ptrs;

    struct RootHandleArrayPtr {
        bool is_sampler = false;
    };

    std::unordered_map<uint32_t, RootHandleArrayPtr> root_handle_array_ptrs;

    std::unordered_map<uint32_t, uint32_t> handle_tex_slot;

    std::unordered_map<uint32_t, uint32_t> handle_samp_slot;

    std::unordered_map<uint32_t, nir_variable *> local_alloca_vars;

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

    std::unordered_map<uint32_t, uint32_t> shared_global_offsets;

    std::unordered_map<uint32_t, nir_variable *> out_vars;

    std::unordered_map<uint32_t, StageInRef> stage_in_vars;

    NVAirStatus fatal_status = NVAIR_OK;

    uint32_t scratch_cursor = 0;

    uint8_t target_sm = 75u;

    ScratchLayoutInfo *scratch_layout = nullptr;

    struct ScratchRegionMask {
        uint64_t lo = 0ULL;
        std::vector<uint64_t> extra;

        bool empty() const { return lo == 0ULL && extra.empty(); }
        explicit operator bool() const { return !empty(); }

        void set(size_t idx) {
            if (idx < 64u) {
                lo |= (1ULL << idx);
            } else {
                const size_t w = (idx >> 6) - 1u;
                if (w >= extra.size()) {
                    extra.resize(w + 1u, 0ULL);
                }
                extra[w] |= (1ULL << (idx & 63u));
            }
        }

        ScratchRegionMask operator|(const ScratchRegionMask &o) const {
            ScratchRegionMask r = *this;
            r.lo |= o.lo;
            if (o.extra.size() > r.extra.size()) {
                r.extra.resize(o.extra.size(), 0ULL);
            }
            for (size_t i = 0u; i < o.extra.size(); ++i) {
                r.extra[i] |= o.extra[i];
            }
            return r;
        }

        template <typename Fn>
        void for_each(Fn &&fn) const {
            uint64_t m = lo;
            while (m != 0ULL) {
                fn(static_cast<size_t>(__builtin_ctzll(m)));
                m &= m - 1ULL;
            }
            for (size_t w = 0u; w < extra.size(); ++w) {
                uint64_t em = extra[w];
                while (em != 0ULL) {
                    fn((w + 1u) * 64u + static_cast<size_t>(__builtin_ctzll(em)));
                    em &= em - 1ULL;
                }
            }
        }
    };

    std::unordered_map<uint32_t, ScratchRegionMask> scratch_ptr_mask;

    struct OversizedAggSlot {
        uint32_t scratch_off = 0;
        uint32_t byte_size = 0;
        uint32_t type_id = kInvalidId;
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
        nir_def *qnan = nir_ior_imm(&b, hi16, 0x0040u);
        nir_def *lsb = nir_iand_imm(&b, nir_ushr_imm(&b, v32, 16), 1u);
        nir_def *rounded = nir_iadd(&b, v32, nir_iadd_imm(&b, lsb, 0x7fffu));
        nir_def *rne = nir_u2u16(&b, nir_ushr_imm(&b, rounded, 16));
        return nir_bcsel(&b, is_nan, qnan, rne);
    }

    void emit_atomic_ordering_pre_barrier(uint32_t ordering, uint32_t aspace) {
        // LLVM AtomicOrdering: 5 = Release, 6 = AcqRel, 7 = SeqCst.
        if (ordering < 5u) {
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
        // LLVM AtomicOrdering: 4 = Acquire, 6 = AcqRel, 7 = SeqCst.
        if (ordering != 4u && ordering != 6u && ordering != 7u) {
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

    uint32_t alloc_scratch_temp(uint32_t byte_size, uint32_t align = 4u) {
        const uint32_t a = std::max<uint32_t>(4u, align);
        const uint32_t off = (scratch_cursor + a - 1u) & ~(a - 1u);
        const uint32_t sz = std::max<uint32_t>(4u, byte_size);
        scratch_cursor = off + sz;
        nir->scratch_size = scratch_cursor;
        if (scratch_layout) {
            scratch_layout->regions.push_back({off, scratch_cursor, true});
        }
        return off;
    }

    void emit_mem_copy_loop(uint32_t dst_aspace,
                            nir_def *dst_base,
                            uint32_t dst_align,
                            uint32_t src_aspace,
                            nir_def *src_base,
                            uint32_t src_align,
                            bool src_is_ro,
                            bool src_is_hw_cbuf,
                            uint8_t src_cbuf_bank,
                            uint32_t total_bytes);
    void mark_scratch_regions_dynamic(const ScratchRegionMask &mask) {
        if (!scratch_layout) {
            return;
        }
        mask.for_each([&](size_t idx) {
            if (idx < scratch_layout->regions.size()) {
                scratch_layout->regions[idx].ever_dynamic = true;
            }
        });
    }

    void mark_scratch_untracked() {
        if (scratch_layout) {
            scratch_layout->has_untracked_ptr = true;
        }
    }

    std::unordered_map<uint32_t, std::vector<uint8_t>> const_global_bytes;

    std::unordered_set<uint32_t> defined_func_const_globals;

    std::unordered_map<uint32_t, nir_variable *> const_global_temp_vars;

    std::unordered_map<uint32_t, uint32_t> const_global_rodata_offsets;

    std::unordered_set<uint32_t> const_global_force_rodata;

    std::vector<uint8_t> *rodata_pool = nullptr;

    struct ConstGlobalPtr {
        uint32_t root_gid = kInvalidId;
        uint64_t static_byte_off = 0;
        bool is_static = true;
    };

    std::unordered_map<uint32_t, ConstGlobalPtr> const_global_ptrs;

    bool is_inlined = false;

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

    void serialize_const_val(uint32_t vid, uint32_t ty_id, uint8_t *dst, size_t dst_sz) const;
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
    bool is_const_global_temp(uint32_t gid) const {
        if (const_global_force_rodata.count(gid)) {
            return false;
        }
        auto git = const_global_bytes.find(gid);
        return git != const_global_bytes.end() && git->second.size() <= 64u;
    }

    nir_def *ensure_const_global_backing(uint32_t gid, bool &out_is_temp_var);
    nir_def *const_global_address(uint32_t vid, const ConstGlobalPtr &ptr, nir_variable *&lut);
    nir_def *load_from_const_temp_var(
        nir_variable *var, nir_def *byte_off, unsigned comps, unsigned bits, uint32_t align);
    bool decode_const_gep(const AirValue &v, uint32_t &out_base_vid, uint64_t &out_byte_off) const;
    uint32_t get_ptr_space(uint32_t vid) const;
    nir_def *materialize_const(const AirValue &v);
    nir_def *lookup_function_constant(uint32_t fc_index, uint32_t elem_ty);
    nir_def *get_val(uint32_t vid) {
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

    AggLeafMeta capture_leaf_meta(uint32_t vid) const;
    void apply_leaf_meta(uint32_t vid, const AggLeafMeta &m) {
        if (m.has_addrspace) {
            ptr_addrspace[vid] = m.addrspace;
        }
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
        if (m.is_root_handle_array) {
            root_handle_array_ptrs[vid] = RootHandleArrayPtr {m.root_handle_array_is_sampler};
        }
        if (m.stage_in.var) {
            stage_in_vars[vid] = m.stage_in;
        }
    }

    static AggLeafMeta merge_leaf_meta(const AggLeafMeta &a, const AggLeafMeta &b_meta) {
        AggLeafMeta out;
        if (a.has_addrspace && b_meta.has_addrspace && a.addrspace == b_meta.addrspace) {
            out.has_addrspace = true;
            out.addrspace = a.addrspace;
        }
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
        if (a.is_root_handle_array &&
            b_meta.is_root_handle_array &&
            a.root_handle_array_is_sampler == b_meta.root_handle_array_is_sampler) {
            out.is_root_handle_array = true;
            out.root_handle_array_is_sampler = a.root_handle_array_is_sampler;
        }
        if (a.stage_in.var &&
            a.stage_in.var == b_meta.stage_in.var &&
            a.stage_in.comp_offset == b_meta.stage_in.comp_offset) {
            out.stage_in = a.stage_in;
        }
        return out;
    }

    static uint32_t pow2_factor_u64(uint64_t v);
    uint32_t get_ptr_max_align(uint32_t vid, int depth = 0) const;
    uint32_t compute_min_shift_amount(uint32_t vid, int depth) const;
    uint32_t compute_int_align_rec(uint32_t vid, int depth, std::unordered_set<uint32_t> &visited) const;
    uint32_t compute_int_align(uint32_t vid, int depth = 0) const;
    bool int_derives_from_ptrtoint(uint32_t vid, int depth = 0) const;
    uint32_t compute_gep_max_align(const AirInst &inst) const;
    uint32_t compute_gep_known_align(const AirInst &inst) const;
    uint32_t get_known_ptr_align(uint32_t vid, int depth = 0) const;
    void materialize_const_agg(const AirValue *v, uint32_t ty_id, AggValue &out, int depth = 0);
    AggValue get_agg_val(uint32_t vid);
    void bind_val(uint32_t vid, nir_def *def) {
        if (!multi_block) {
            ssa_map[vid] = def;
            return;
        }
        auto vit = cross_vars.find(vid);
        if (vit != cross_vars.end()) {
            store_var_typed(&b, vit->second, def);
            if (def && def->bit_size == 32u && def->num_components == 1u) {
                local_var_last_def[vit->second] = {nir_cursor_current_block(b.cursor), def};
            } else {
                local_var_last_def.erase(vit->second);
            }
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
                                    int depth) const;
    bool fn_param_may_be_written_or_escape(const AirFunction &cur_fn,
                                           uint32_t root_vid,
                                           std::unordered_set<uint64_t> &active_pairs,
                                           int depth) const;
    bool fn_param_reads_precede_all_global_writes(const AirFunction &cur_fn,
                                                  uint32_t root_vid,
                                                  const std::unordered_map<uint32_t, uint32_t> &seed_aspaces) const;
    bool fn_params_reads_precede_all_global_writes(const AirFunction &cur_fn,
                                                   const std::unordered_set<uint32_t> &root_vids,
                                                   const std::unordered_map<uint32_t, uint32_t> &seed_aspaces,
                                                   std::unordered_set<uint32_t> &active_fns,
                                                   int depth,
                                                   bool *out_reads_any,
                                                   bool *out_writes_any) const;
    struct HwCbufCand {
        uint32_t arg_vid = kInvalidId;
        uint32_t slot = 0;
        uint64_t max_end = 0;
        bool is_device_ro = false;
        bool has_dynamic_offset = false;
        bool disqualified = false;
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
    nir_variable *get_or_create_output_var(uint32_t out_idx, uint32_t val_ty);
    void emit_return_outputs(const AirInst &inst);
    uint32_t air_fmf_to_nir_fp_ctrl(uint32_t fmf) const {
        // Preserve NaN semantics on graphics stages (e.g. Liquid Glass SDF clamps/comparisons)
        // while letting fast-math compute kernels benefit from full algebraic simplification.
        const bool preserve_nan_fast = (!nir || nir->info.stage != MESA_SHADER_COMPUTE);
        if ((fmf & 0x01u) != 0u) {
            return preserve_nan_fast ? (nir_fp_fast_math | nir_fp_preserve_nan) : nir_fp_fast_math;
        }
        uint32_t ctrl = preserve_nan_fast ? nir_fp_preserve_nan : nir_fp_fast_math;
        if ((fmf & 0x02u) == 0u)
            ctrl |= nir_fp_preserve_nan;
        if ((fmf & 0x08u) == 0u)
            ctrl |= nir_fp_preserve_signed_zero;
        if ((fmf & 0x04u) == 0u)
            ctrl |= nir_fp_preserve_inf;
        // Allow FFMA contraction on graphics shaders (important for ANGLE WebGL / MoltenVK
        // fragment math where AIR fast-math flags are 0) while preserving NaN/Inf/reassoc guards.
        if ((fmf & 0x20u) == 0u) {
            if (!preserve_nan_fast)
                ctrl |= nir_fp_no_contract;
            ctrl |= nir_fp_no_transform;
        }
        if ((fmf & 0x80u) == 0u)
            ctrl |= nir_fp_no_reassoc | nir_fp_no_transform;
        if ((fmf & 0x10u) == 0u)
            ctrl |= nir_fp_no_transform;
        return ctrl;
    }

    nir_def *lower_binop(BinOpKind op, nir_def *lhs, nir_def *rhs, uint32_t fmf = 0u);
    nir_def *lower_cast(CastKind ck, nir_def *src, uint32_t dst_ty, uint32_t src_ty = kInvalidId);
    nir_def *lower_cmp(uint32_t pred, bool is_fcmp, nir_def *lhs, nir_def *rhs);
    bool resolve_const_global_ptr(uint32_t vid, ConstGlobalPtr &out) const;
    nir_def *emit_load_root_handle_array(const RootHandleArrayPtr &ha,
                                         nir_def *llvm_off,
                                         unsigned comps,
                                         unsigned bits,
                                         uint32_t result_val = kInvalidId,
                                         uint32_t *out_const_slot = nullptr);
    nir_def *lower_gep(const AirInst &inst);
    void lower_texture_call(const AirInst &inst, const std::string &cname, const AirTexCallInfo &tc);
    bool lower_graphics_call(const AirInst &inst, const std::string &cname);
    void emit_inline_return(const AirInst &inst);
    static std::string strip_visible_fn_suffix(const std::string &name);
    void inline_resolved_callee(const AirInst &inst,
                                const AirModule &callee_mod,
                                const AirFunction &callee,
                                const NVAirCompileOptions *callee_opts,
                                nir_variable *ext_ret_var,
                                const std::vector<nir_variable *> *ext_ret_agg_vars,
                                const std::vector<nir_def *> *pre_args = nullptr,
                                const std::vector<AggValue> *pre_agg_args = nullptr);
    static bool air_type_shape_compatible(const AirModule &mod_a, uint32_t ty_a, const AirModule &mod_b, uint32_t ty_b);
    bool callee_matches_indirect_call(const AirInst &inst,
                                      const AirModule &callee_mod,
                                      const AirFunction &callee) const;
    bool try_lower_indirect_call(const AirInst &inst);
    bool try_inline_module_call(const AirInst &inst, const std::string &cname);
    void lower_simdgroup_matrix_call(const AirInst &inst, const std::string &cname);
    void lower_memory_call(const AirInst &inst, bool fill, bool move);
    nir_def *dispatch_size();
    nir_def *group_position();
    nir_def *global_position();
    nir_def *opencl_channel(uint32_t handle, bool order);
    bool lower_opencl_call(const AirInst &inst, const std::string &name);
    void lower_call(const AirInst &inst);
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

    size_t count_agg_leaves(uint32_t ty_id) const {
        if (ty_id >= mod.types.size()) {
            return 1u;
        }
        const AirType &t = mod.types[ty_id];
        if (t.kind == TypeKind::Struct) {
            size_t total = 0u;
            for (uint32_t ft : t.fields) {
                total += count_agg_leaves(ft);
                if (total > 32u)
                    return total;
            }
            return total;
        }
        if (t.kind == TypeKind::Array) {
            if (t.num_elems > 32u)
                return 33u;
            return static_cast<size_t>(t.num_elems) * count_agg_leaves(t.elem_type);
        }
        return 1u;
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
    void find_escaped_allocas();
    void propagate_pointer_provenance();
    void run_body();
    NVAirStatus run() {
        run_body();
        if (fatal_status != NVAIR_OK) {
            return fatal_status;
        }

        if (nir->info.stage == MESA_SHADER_FRAGMENT) {
            nir_lower_returns(nir);
        }
        nir_split_struct_vars(nir, nir_var_function_temp);
        nir_split_array_vars(nir, nir_var_function_temp);
        nir_shrink_vec_array_vars(nir, nir_var_function_temp);
        nir_opt_copy_prop_vars(nir);
        nir_opt_dead_write_vars(nir);
        nir_lower_vars_to_ssa(nir);
        for (int pass = 0; pass < 4; ++pass) {
            bool progress = false;
            progress |= nir_opt_copy_prop(nir);
            progress |= nir_opt_constant_folding(nir);
            progress |= nir_opt_dce(nir);
            progress |= nir_opt_dead_cf(nir);
            if (!progress) {
                break;
            }
        }
        nir_shader_gather_info(nir, b.impl);
        return NVAIR_OK;
    }
};

}

#endif
