//
// air_provenance.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

#include <climits>
#include <deque>

namespace nvair {

static bool is_memory_marker(const std::string &name) {
    return name.starts_with("llvm.lifetime.") || name.starts_with("llvm.dbg.") || name.starts_with("llvm.invariant.");
}

static bool is_memory_copy_or_fill(const std::string &name) {
    return name.starts_with("llvm.memcpy.") || name.starts_with("llvm.memmove.") || name.starts_with("llvm.memset.");
}

static uint64_t memory_intrinsic_bytes(const AirModule &mod, const AirFunction &fn, const AirInst &inst) {
    const auto &args = inst.operands;
    const auto *size = args.size() > 3 ? get_value(mod, &fn, args[3]) : nullptr;
    return size && (size->kind == ValueKind::ConstInt || size->kind == ValueKind::ConstNull) ? size->int_val
                                                                                             : UINT64_MAX;
}

uint32_t AirToNirConverter::pow2_factor_u64(uint64_t v) {
    if (v == 0ULL) {
        return 16u;
    }
    const uint64_t p = v & (~v + 1ULL);
    return p > 16ULL ? 16u : static_cast<uint32_t>(p);
}

uint32_t AirToNirConverter::get_ptr_max_align(uint32_t vid, int depth) const {
    if (depth >= 8) {
        return 16u;
    }
    auto it = ptr_max_align.find(vid);
    if (it != ptr_max_align.end() && it->second > 0u) {
        return it->second;
    }
    const AirValue *v = get_value(mod, &fn, vid);
    if (!v) {
        return 16u;
    }
    if (v->kind == ValueKind::GlobalVar) {
        const uint64_t a =
            std::max<uint64_t>({1ULL, mod.type_align_bytes(v->global_elem_type), static_cast<uint64_t>(v->align)});
        return normalize_align_mul(static_cast<uint32_t>(a > 16ULL ? 16ULL : a), 8u);
    }
    if (v->kind == ValueKind::ConstExpr) {
        if (v->expr_op == ConstCast && v->expr_operands.size() >= 3) {
            return get_ptr_max_align(v->expr_operands[2], depth + 1);
        }
        uint32_t base_vid = kInvalidId;
        uint64_t byte_off = 0;
        if (decode_const_gep(mod, fn, *v, base_vid, byte_off)) {
            return align_for_byte_offset(get_ptr_max_align(base_vid, depth + 1), byte_off);
        }
    }
    return 16u;
}

uint32_t AirToNirConverter::compute_min_shift_amount(uint32_t vid, int depth) const {
    if (depth >= 8) {
        return 0u;
    }
    const AirValue *v = get_value(mod, &fn, vid);
    if (v) {
        if (v->kind == ValueKind::ConstNull) {
            return 0u;
        }
        if (v->kind == ValueKind::ConstInt) {
            return static_cast<uint32_t>(std::min<uint64_t>(v->int_val, 4ULL));
        }
    }
    auto it = def_inst_map.find(vid);
    if (it == def_inst_map.end()) {
        return 0u;
    }
    const AirInst &in = *it->second;
    if (in.op == InstOp::Select && in.operands.size() >= 3) {
        return std::min(compute_min_shift_amount(in.operands[1], depth + 1),
                        compute_min_shift_amount(in.operands[2], depth + 1));
    }
    if (in.op == InstOp::Cast && !in.operands.empty()) {
        const auto ck = static_cast<CastKind>(in.subop);
        if (ck == CastKind::ZExt || ck == CastKind::SExt) {
            return compute_min_shift_amount(in.operands[0], depth + 1);
        }
    }
    return 0u;
}

uint32_t AirToNirConverter::compute_int_align_rec(uint32_t vid,
                                                  int depth,
                                                  std::unordered_set<uint32_t> &visited) const {
    if (depth >= 12) {
        return 1u;
    }
    const AirValue *v = get_value(mod, &fn, vid);
    if (v) {
        if (v->kind == ValueKind::ConstNull) {
            return 16u;
        }
        if (v->kind == ValueKind::ConstInt) {
            return pow2_factor_u64(v->int_val);
        }
    }
    auto it = def_inst_map.find(vid);
    if (it == def_inst_map.end()) {
        return 1u;
    }
    if (!visited.insert(vid).second) {
        return 16u;
    }
    struct ScopeErase {
        std::unordered_set<uint32_t> &s;
        uint32_t k;
        ~ScopeErase() { s.erase(k); }
    } guard {visited, vid};
    const AirInst &in = *it->second;
    if (in.op == InstOp::BinOp && in.operands.size() >= 2) {
        const auto bk = static_cast<BinOpKind>(in.subop);
        switch (bk) {
        case BinOpKind::Add:
        case BinOpKind::Sub:
        case BinOpKind::Or:
        case BinOpKind::Xor:
            return std::min(compute_int_align_rec(in.operands[0], depth + 1, visited),
                            compute_int_align_rec(in.operands[1], depth + 1, visited));
        case BinOpKind::Mul: {
            const uint32_t a = compute_int_align_rec(in.operands[0], depth + 1, visited);
            const uint32_t b_al = compute_int_align_rec(in.operands[1], depth + 1, visited);
            const uint32_t prod = a * b_al;
            return prod > 16u ? 16u : prod;
        }
        case BinOpKind::Shl: {
            const uint32_t a = compute_int_align_rec(in.operands[0], depth + 1, visited);
            const uint32_t sh = compute_min_shift_amount(in.operands[1], depth + 1);
            const uint32_t res = a << sh;
            return res > 16u ? 16u : res;
        }
        case BinOpKind::LShr: {
            const AirValue *sv = get_value(mod, &fn, in.operands[1]);
            if (sv && sv->kind == ValueKind::ConstInt && sv->int_val < 32ULL) {
                const uint32_t a = compute_int_align_rec(in.operands[0], depth + 1, visited);
                const uint32_t res = a >> static_cast<uint32_t>(sv->int_val);
                return res ? res : 1u;
            }
            return 1u;
        }
        case BinOpKind::And:
            return std::max(compute_int_align_rec(in.operands[0], depth + 1, visited),
                            compute_int_align_rec(in.operands[1], depth + 1, visited));
        default:
            return 1u;
        }
    }
    if (in.op == InstOp::Cast && !in.operands.empty()) {
        const auto ck = static_cast<CastKind>(in.subop);
        if (ck == CastKind::ZExt || ck == CastKind::SExt || ck == CastKind::BitCast) {
            return compute_int_align_rec(in.operands[0], depth + 1, visited);
        }
        if (ck == CastKind::PtrToInt) {
            const uint32_t ka = get_known_ptr_align(in.operands[0], depth + 1);
            return ka ? ka : 1u;
        }
        if (ck == CastKind::Trunc) {
            const unsigned dst_bits = scalar_bit_size(mod, in.type_id);
            const uint32_t cap = (dst_bits >= 4u) ? 16u : (1u << dst_bits);
            return std::min(compute_int_align_rec(in.operands[0], depth + 1, visited), cap);
        }
    }
    if (in.op == InstOp::Freeze && !in.operands.empty()) {
        return compute_int_align_rec(in.operands[0], depth + 1, visited);
    }
    if (in.op == InstOp::Select && in.operands.size() >= 3) {
        return std::min(compute_int_align_rec(in.operands[1], depth + 1, visited),
                        compute_int_align_rec(in.operands[2], depth + 1, visited));
    }
    if (in.op == InstOp::Phi && !in.operands.empty()) {
        uint32_t al = 16u;
        bool any = false;
        for (uint32_t opv : in.operands) {
            if (visited.count(opv)) {
                continue;
            }
            any = true;
            al = std::min(al, compute_int_align_rec(opv, depth + 1, visited));
        }
        return any ? al : 1u;
    }
    return 1u;
}

uint32_t AirToNirConverter::compute_int_align(uint32_t vid, int depth) const {
    std::unordered_set<uint32_t> visited;
    return compute_int_align_rec(vid, depth, visited);
}

bool AirToNirConverter::int_derives_from_ptrtoint(uint32_t vid, int depth) const {
    if (depth >= 8) {
        return false;
    }
    auto it = def_inst_map.find(vid);
    if (it == def_inst_map.end()) {
        return false;
    }
    const AirInst &in = *it->second;
    if (in.op == InstOp::Cast && !in.operands.empty()) {
        const auto ck = static_cast<CastKind>(in.subop);
        if (ck == CastKind::PtrToInt) {
            return true;
        }
        if (ck == CastKind::ZExt || ck == CastKind::SExt || ck == CastKind::Trunc || ck == CastKind::BitCast) {
            return int_derives_from_ptrtoint(in.operands[0], depth + 1);
        }
        return false;
    }
    if (in.op == InstOp::Freeze && !in.operands.empty()) {
        return int_derives_from_ptrtoint(in.operands[0], depth + 1);
    }
    if (in.op == InstOp::BinOp && in.operands.size() >= 2) {
        return int_derives_from_ptrtoint(in.operands[0], depth + 1) ||
               int_derives_from_ptrtoint(in.operands[1], depth + 1);
    }
    if (in.op == InstOp::Select && in.operands.size() >= 3) {
        return int_derives_from_ptrtoint(in.operands[1], depth + 1) ||
               int_derives_from_ptrtoint(in.operands[2], depth + 1);
    }
    return false;
}

uint32_t AirToNirConverter::gep_offset_alignment(const AirInst &inst, uint32_t *constant) const {
    uint32_t alignment = 16u;
    auto add = [&](uint64_t offset) {
        if (constant)
            *constant += static_cast<uint32_t>(offset);
        else
            alignment = align_for_byte_offset(alignment, offset);
    };
    uint32_t type = inst.explicit_type_id;
    for (size_t i = 1; i < inst.operands.size(); ++i) {
        if (type >= mod.types.size())
            return 1u;
        const auto index = inst.operands[i];
        const auto *value = get_value(mod, &fn, index);
        const bool literal = value && (value->kind == ValueKind::ConstInt || value->kind == ValueKind::ConstNull);
        const uint64_t n = literal && value->kind == ValueKind::ConstInt ? value->int_val : 0u;
        if (i > 1) {
            const auto &t = mod.types[type];
            if (t.kind == TypeKind::Struct) {
                if (!literal || n >= t.fields.size())
                    return 1u;
                add(mod.struct_field_offset(type, static_cast<uint32_t>(n)));
                type = t.fields[n];
                continue;
            }
            if (t.kind != TypeKind::Array && t.kind != TypeKind::Vector)
                return 1u;
            type = t.elem_type;
        }
        const auto stride = mod.type_size_bytes(type);
        if (literal)
            add(n * stride);
        else
            alignment = std::min(alignment, pow2_factor_u64(stride) * compute_int_align(index));
    }
    return alignment;
}

bool AirToNirConverter::propagate_gep_alignment(const AirInst &inst) {
    const auto base = inst.operands.front();
    const auto alignment = gep_offset_alignment(inst);
    const auto known = std::min(get_known_ptr_align(base), alignment);
    const auto maximum = std::min(get_ptr_max_align(base), alignment);
    bool changed = false;
    auto constrain = [&](auto &bounds, uint32_t bound) {
        auto [it, inserted] = bounds.try_emplace(inst.result_val, bound);
        if (inserted || bound < it->second) {
            it->second = bound;
            changed = true;
        }
    };
    if (known)
        constrain(ptr_known_align, known);
    if (maximum < 16u)
        constrain(ptr_max_align, maximum);
    return changed;
}

uint32_t AirToNirConverter::get_known_ptr_align(uint32_t vid, int depth) const {
    if (depth > 8) {
        return 0u;
    }
    auto it = ptr_known_align.find(vid);
    if (it != ptr_known_align.end() && it->second > 0u) {
        return it->second;
    }
    const AirValue *v = get_value(mod, &fn, vid);
    if (!v) {
        return 0u;
    }
    if (v->kind == ValueKind::GlobalVar) {
        uint64_t min_al = 1ULL;
        if (v->addrspace == kAddrSpaceThreadgroup && mod.type_size_bytes(v->global_elem_type) >= 16ULL) {
            min_al = 16ULL;
        }
        const uint64_t a =
            std::max<uint64_t>({min_al, mod.type_align_bytes(v->global_elem_type), static_cast<uint64_t>(v->align)});
        return static_cast<uint32_t>(a > 16ULL ? 16ULL : a);
    }
    if (v->kind == ValueKind::ConstExpr) {
        if (v->expr_op == ConstCast && v->expr_operands.size() >= 3) {
            return get_known_ptr_align(v->expr_operands[2], depth + 1);
        }
        uint32_t base_vid = kInvalidId;
        uint64_t byte_off = 0;
        if (decode_const_gep(mod, fn, *v, base_vid, byte_off)) {
            const uint32_t base_al = get_known_ptr_align(base_vid, depth + 1);
            return base_al > 0u ? align_for_byte_offset(base_al, byte_off) : 0u;
        }
    }
    return 0u;
}

static bool is_sincos(std::string_view name) {
    if (!name.starts_with("air."))
        return false;
    name.remove_prefix(4);
    for (std::string_view prefix : {"fast_", "precise_", "native_"}) {
        if (name.starts_with(prefix)) {
            name.remove_prefix(prefix.size());
            break;
        }
    }
    return name.starts_with("sincos.") || name.starts_with("sincospi.");
}

bool AirToNirConverter::is_known_readonly_decl_name(const std::string &cn) {
    return cn.find("air.read_texture_") == 0 ||
           cn.find("air.sample_") == 0 ||
           cn.find("air.gather_") == 0 ||
           cn.find("air.get_width") == 0 ||
           cn.find("air.get_height") == 0 ||
           cn.find("air.get_depth") == 0 ||
           cn.find("air.get_num_") == 0 ||
           cn.find("air.get_array_size") == 0 ||
           cn.find("air.calculate_lod") == 0 ||
           cn.find("air.is_null_texture") == 0 ||
           cn.find("air.get_buffer_size") == 0 ||
           cn.find("air.convert.") == 0 ||
           cn.find("air.fast_") == 0 ||
           cn.find("air.precise_") == 0 ||
           cn.find("air.fma.") == 0 ||
           cn.find("air.clamp.") == 0 ||
           cn.find("air.select.") == 0 ||
           cn.find("air.shuffle") == 0 ||
           cn.find("air.simd_") == 0 ||
           cn.find("air.quad_") == 0 ||
           cn.find("air.dot.") == 0 ||
           cn.find("air.cross.") == 0 ||
           cn.find("air.length.") == 0 ||
           cn.find("air.normalize.") == 0 ||
           cn.find("air.rsqrt.") == 0 ||
           cn.find("air.sqrt.") == 0 ||
           cn.find("air.min.") == 0 ||
           cn.find("air.max.") == 0 ||
           cn.find("air.abs.") == 0 ||
           cn.find("air.popcount.") == 0 ||
           cn.find("air.clz.") == 0 ||
           cn.find("air.ctz.") == 0 ||
           cn.find("air.reverse_bits.") == 0 ||
           cn.find("air.is_uniform") == 0 ||
           cn.find("air.is_function_constant_defined") == 0 ||
           cn.find("air.normalize_function_constant_predicate") == 0 ||
           cn.find("air.simdgroup_matrix_8x8_load") == 0 ||
           cn.find("air.simdgroup_matrix_8x8_multiply") == 0;
}

bool AirToNirConverter::fn_may_write_global_memory(const AirFunction &cur_fn,
                                                   const std::unordered_map<uint32_t, uint32_t> &seed_aspaces,
                                                   std::unordered_set<uint32_t> &active_fns,
                                                   int depth,
                                                   std::vector<uint32_t> *destinations) const {
    if (depth > 12) {
        return true;
    }
    std::unordered_map<uint32_t, uint32_t> aspace_map = seed_aspaces;
    for (uint32_t vid : cur_fn.arg_vals) {
        if (aspace_map.count(vid)) {
            continue;
        }
        const AirValue *av = get_value(mod, &cur_fn, vid);
        if (av && av->type_id < mod.types.size()) {
            const AirType &t = mod.types[av->type_id];
            if (t.kind == TypeKind::Pointer || t.kind == TypeKind::OpaquePointer) {
                aspace_map[vid] = t.addrspace;
            }
        }
    }
    for (const auto &inst : cur_fn.insts) {
        if (inst.op == InstOp::Alloca) {
            aspace_map[inst.result_val] = kAddrSpacePrivate;
        }
    }
    auto lookup_aspace = [&](uint32_t vid) -> uint32_t {
        auto it = aspace_map.find(vid);
        if (it != aspace_map.end()) {
            return it->second;
        }
        const AirValue *v = get_value(mod, &cur_fn, vid);
        if (v) {
            if (v->kind == ValueKind::GlobalVar) {
                return v->addrspace;
            }
            if (v->type_id < mod.types.size()) {
                const AirType &t = mod.types[v->type_id];
                if (t.kind == TypeKind::Pointer || t.kind == TypeKind::OpaquePointer) {
                    return t.addrspace;
                }
            }
        }
        return kAddrSpaceDevice;
    };
    auto covered_write = [&](uint32_t vid) {
        if (destinations) {
            destinations->push_back(vid);
            return true;
        }
        const uint32_t sp = lookup_aspace(vid);
        return sp == kAddrSpacePrivate || sp == kAddrSpaceThreadgroup || sp == kAddrSpaceObjectPayload;
    };

    for (int pass = 0; !destinations && pass < 16; ++pass) {
        bool changed = false;
        for (const auto &inst : cur_fn.insts) {
            if (inst.op == InstOp::Gep && !inst.operands.empty()) {
                const uint32_t sp = lookup_aspace(inst.operands[0]);
                auto it = aspace_map.find(inst.result_val);
                if (it == aspace_map.end() || it->second != sp) {
                    aspace_map[inst.result_val] = sp;
                    changed = true;
                }
            } else if (inst.op == InstOp::Cast && !inst.operands.empty()) {
                const auto ck = static_cast<CastKind>(inst.subop);
                if (ck == CastKind::BitCast || ck == CastKind::AddrSpaceCast) {
                    uint32_t sp = lookup_aspace(inst.operands[0]);
                    if (ck == CastKind::AddrSpaceCast && inst.type_id < mod.types.size()) {
                        const AirType &dt = mod.types[inst.type_id];
                        if ((dt.kind == TypeKind::Pointer || dt.kind == TypeKind::OpaquePointer) &&
                            dt.addrspace != kAddrSpacePrivate &&
                            dt.addrspace != kAddrSpaceGeneric &&
                            sp == kAddrSpacePrivate) {
                            sp = dt.addrspace;
                        }
                    }
                    auto it = aspace_map.find(inst.result_val);
                    if (it == aspace_map.end() || it->second != sp) {
                        aspace_map[inst.result_val] = sp;
                        changed = true;
                    }
                }
            } else if (inst.op == InstOp::Select && inst.operands.size() >= 3) {
                const uint32_t s1 = lookup_aspace(inst.operands[1]);
                const uint32_t s2 = lookup_aspace(inst.operands[2]);
                const uint32_t sp = (s1 == s2) ? s1 : kAddrSpaceGeneric;
                auto it = aspace_map.find(inst.result_val);
                if (it == aspace_map.end() || it->second != sp) {
                    aspace_map[inst.result_val] = sp;
                    changed = true;
                }
            } else if (inst.op == InstOp::Phi && !inst.operands.empty()) {
                uint32_t sp = lookup_aspace(inst.operands[0]);
                for (size_t i = 1; i < inst.operands.size(); ++i) {
                    if (lookup_aspace(inst.operands[i]) != sp) {
                        sp = kAddrSpaceDevice;
                        break;
                    }
                }
                auto it = aspace_map.find(inst.result_val);
                if (it == aspace_map.end() || it->second != sp) {
                    aspace_map[inst.result_val] = sp;
                    changed = true;
                }
            }
        }
        if (!changed) {
            break;
        }
    }

    for (const auto &inst : cur_fn.insts) {
        if (inst.op == InstOp::Store || inst.op == InstOp::AtomicRmw || inst.op == InstOp::CmpXchg) {
            if (inst.operands.empty() || !covered_write(inst.operands[0])) {
                return true;
            }
        } else if (destinations && inst.op == InstOp::Load && inst.atomic_ordering && !inst.operands.empty()) {
            destinations->push_back(inst.operands[0]);
        } else if (inst.op == InstOp::Fence ||
                   (!destinations && inst.op == InstOp::Load && (inst.atomic_ordering != 0u || inst.is_volatile))) {
            return true;
        } else if (inst.op == InstOp::Cast && static_cast<CastKind>(inst.subop) == CastKind::IntToPtr) {
            return true;
        } else if (inst.op == InstOp::Call) {
            if (inst.operands.empty()) {
                return true;
            }
            const AirValue *cv = get_value(mod, &cur_fn, inst.operands[0]);
            if (!cv || cv->kind != ValueKind::Function || cv->func_index >= mod.functions.size()) {
                return true;
            }
            const AirFunction &callee = mod.functions[cv->func_index];
            const std::string &cn = callee.name;
            if (is_sincos(cn)) {
                if (inst.operands.size() != 3 || !covered_write(inst.operands[2]))
                    return true;
                continue;
            }
            if (cn.find("llvm.memcpy.") == 0 || cn.find("llvm.memmove.") == 0 || cn.find("llvm.memset.") == 0) {
                if (inst.operands.size() < 2 || !covered_write(inst.operands[1])) {
                    return true;
                }
                continue;
            }
            if (destinations && cn.starts_with("air.load.device_coherent."))
                continue;
            if (destinations && cn.starts_with("air.store.device_coherent.") && inst.operands.size() >= 3) {
                destinations->push_back(inst.operands[2]);
                continue;
            }
            if (destinations &&
                cn.starts_with("air.atomic.") &&
                !cn.starts_with("air.atomic.fence") &&
                inst.operands.size() >= 2) {
                destinations->push_back(inst.operands[1]);
                if (cn.find(".cmpxchg.") != std::string::npos && inst.operands.size() >= 3)
                    destinations->push_back(inst.operands[2]);
                continue;
            }
            if (cn.find("air.atomic.") == 0 || cn.find("air.mem_barrier") == 0) {
                return true;
            }
            if (cn.find("air.threadgroup_barrier") == 0 ||
                cn.find("air.wg.barrier") == 0 ||
                cn.find("air.simdgroup_barrier") == 0 ||
                cn.find("air.simdgroup.barrier") == 0) {
                // Only barriers without mem_device (1) or mem_texture (4) leave global memory unsynchronized.
                if (inst.operands.size() >= 2) {
                    const AirValue *fv = get_value(mod, &cur_fn, inst.operands[1]);
                    if (fv && fv->kind == ValueKind::ConstInt && (fv->int_val & 5ULL) == 0ULL) {
                        continue;
                    }
                }
                return true;
            }
            if (is_memory_marker(cn) ||
                cn == "llvm.assume" ||
                cn.find("llvm.expect.") == 0 ||
                cn.find("air.discard_fragment") == 0) {
                continue;
            }
            if (callee.is_declaration) {
                const AirParamAttr fn_pa = mod.get_param_attr(callee.param_attr_id, UINT32_MAX);
                const AirParamAttr cs_pa = mod.get_param_attr(inst.param_attr_id, UINT32_MAX);
                if (fn_pa.is_readnone ||
                    fn_pa.is_readonly ||
                    cs_pa.is_readnone ||
                    cs_pa.is_readonly ||
                    is_known_readonly_decl_name(cn)) {
                    continue;
                }
                return true;
            }
            if (!active_fns.insert(cv->func_index).second) {
                return true;
            }
            std::unordered_map<uint32_t, uint32_t> sub_aspaces;
            const size_t nargs = std::min(callee.arg_vals.size(), inst.operands.size() - 1u);
            for (size_t k = 0; k < nargs; ++k) {
                sub_aspaces[callee.arg_vals[k]] = lookup_aspace(inst.operands[1u + k]);
            }
            const bool sub_writes = fn_may_write_global_memory(callee, sub_aspaces, active_fns, depth + 1);
            active_fns.erase(cv->func_index);
            if (sub_writes) {
                return true;
            }
        }
    }
    return false;
}

bool AirToNirConverter::fn_param_may_be_written_or_escape(const AirFunction &cur_fn,
                                                          uint32_t root_vid,
                                                          std::unordered_set<uint64_t> &active_pairs,
                                                          int depth,
                                                          bool *ordered_read) const {
    if (depth > 12) {
        return true;
    }
    std::unordered_set<uint32_t> tracked;
    tracked.insert(root_vid);
    for (;;) {
        bool changed = false;
        for (const auto &inst : cur_fn.insts) {
            if (tracked.count(inst.result_val)) {
                continue;
            }
            if (inst.op == InstOp::Gep && !inst.operands.empty() && tracked.count(inst.operands[0])) {
                tracked.insert(inst.result_val);
                changed = true;
            } else if (inst.op == InstOp::Cast &&
                       !inst.operands.empty() &&
                       (static_cast<CastKind>(inst.subop) == CastKind::BitCast ||
                        static_cast<CastKind>(inst.subop) == CastKind::AddrSpaceCast) &&
                       tracked.count(inst.operands[0])) {
                tracked.insert(inst.result_val);
                changed = true;
            } else if (inst.op == InstOp::Select &&
                       inst.operands.size() >= 3 &&
                       (tracked.count(inst.operands[1]) || tracked.count(inst.operands[2]))) {
                tracked.insert(inst.result_val);
                changed = true;
            } else if (inst.op == InstOp::Phi) {
                for (uint32_t opv : inst.operands) {
                    if (tracked.count(opv)) {
                        tracked.insert(inst.result_val);
                        changed = true;
                        break;
                    }
                }
            }
        }
        if (!changed) {
            break;
        }
    }

    for (const auto &inst : cur_fn.insts) {
        if (ordered_read &&
            inst.op == InstOp::Load &&
            (inst.is_volatile || inst.atomic_ordering) &&
            !inst.operands.empty() &&
            tracked.count(inst.operands[0]))
            *ordered_read = true;
        if (inst.op == InstOp::Load ||
            inst.op == InstOp::Gep ||
            inst.op == InstOp::Select ||
            inst.op == InstOp::Phi ||
            inst.op == InstOp::Cmp) {
            continue;
        }
        if (inst.op == InstOp::Cast) {
            const auto ck = static_cast<CastKind>(inst.subop);
            if (ck == CastKind::BitCast || ck == CastKind::AddrSpaceCast) {
                continue;
            }
            if (!inst.operands.empty() && tracked.count(inst.operands[0])) {
                return true;
            }
            continue;
        }
        if (inst.op == InstOp::Store || inst.op == InstOp::AtomicRmw || inst.op == InstOp::CmpXchg) {
            for (uint32_t opv : inst.operands) {
                if (tracked.count(opv)) {
                    return true;
                }
            }
            continue;
        }
        if (inst.op == InstOp::Call) {
            bool uses_tracked = false;
            for (size_t oi = 1; oi < inst.operands.size(); ++oi) {
                if (tracked.count(inst.operands[oi])) {
                    uses_tracked = true;
                    break;
                }
            }
            if (!uses_tracked) {
                continue;
            }
            const AirValue *cv = !inst.operands.empty() ? get_value(mod, &cur_fn, inst.operands[0]) : nullptr;
            if (!cv || cv->kind != ValueKind::Function || cv->func_index >= mod.functions.size()) {
                return true;
            }
            const AirFunction &callee = mod.functions[cv->func_index];
            const std::string &cn = callee.name;
            if (is_sincos(cn)) {
                if (inst.operands.size() != 3 || tracked.count(inst.operands[2]))
                    return true;
                continue;
            }
            if (ordered_read && cn.starts_with("air.load.device_coherent."))
                *ordered_read = true;
            if (is_memory_marker(cn)) {
                continue;
            }
            if (cn.find("llvm.memcpy.") == 0 || cn.find("llvm.memmove.") == 0) {
                if (inst.operands.size() >= 2 && tracked.count(inst.operands[1])) {
                    return true;
                }
                continue;
            }
            if (cn.find("llvm.memset.") == 0) {
                if (inst.operands.size() >= 2 && tracked.count(inst.operands[1])) {
                    return true;
                }
                continue;
            }
            if (callee.is_declaration) {
                if (cn.find("air.store.") == 0 ||
                    cn.find("air.atomic.") == 0 ||
                    cn.find("air.simdgroup_matrix_8x8_store") == 0) {
                    return true;
                }
                if (cn.find("air.simdgroup_matrix_8x8_load") == 0) {
                    continue;
                }
                const AirParamAttr fn_pa = mod.get_param_attr(callee.param_attr_id, UINT32_MAX);
                const AirParamAttr cs_pa = mod.get_param_attr(inst.param_attr_id, UINT32_MAX);
                if (fn_pa.is_readnone ||
                    fn_pa.is_readonly ||
                    cs_pa.is_readnone ||
                    cs_pa.is_readonly ||
                    is_known_readonly_decl_name(cn)) {
                    continue;
                }
                bool all_ro_nocap = true;
                for (size_t oi = 1; oi < inst.operands.size(); ++oi) {
                    if (!tracked.count(inst.operands[oi])) {
                        continue;
                    }
                    const AirParamAttr p1 = mod.get_param_attr(callee.param_attr_id, static_cast<uint32_t>(oi));
                    const AirParamAttr p2 = mod.get_param_attr(inst.param_attr_id, static_cast<uint32_t>(oi));
                    if (!((p1.is_readonly || p2.is_readonly) && (p1.is_nocapture || p2.is_nocapture))) {
                        all_ro_nocap = false;
                        break;
                    }
                }
                if (all_ro_nocap) {
                    continue;
                }
                return true;
            }
            for (size_t oi = 1; oi < inst.operands.size(); ++oi) {
                if (!tracked.count(inst.operands[oi])) {
                    continue;
                }
                const size_t k = oi - 1u;
                if (k >= callee.arg_vals.size()) {
                    return true;
                }
                const uint64_t key = (static_cast<uint64_t>(cv->func_index) << 32) | static_cast<uint32_t>(k);
                if (!active_pairs.insert(key).second) {
                    return true;
                }
                const bool bad = fn_param_may_be_written_or_escape(
                    callee, callee.arg_vals[k], active_pairs, depth + 1, ordered_read);
                active_pairs.erase(key);
                if (bad) {
                    return true;
                }
            }
            continue;
        }
        for (uint32_t opv : inst.operands) {
            if (tracked.count(opv)) {
                return true;
            }
        }
    }
    return false;
}

void AirToNirConverter::analyze_hw_cbuf_fn(const AirFunction &cur_fn,
                                           std::unordered_map<uint32_t, HwCbufDerived> &ptrs,
                                           std::vector<HwCbufCand> &cands,
                                           std::unordered_set<uint64_t> &active_stack,
                                           std::unordered_map<uint64_t, uint64_t> &visited_max_off,
                                           int depth) const {
    if (depth > 8) {
        for (const auto &kv : ptrs) {
            cands[kv.second.cand_idx].disqualified = true;
        }
        return;
    }

    bool converged = false;
    for (int pass = 0; pass < 32; ++pass) {
        bool changed = false;
        for (const auto &inst : cur_fn.insts) {
            if (inst.op == InstOp::Cast && !inst.operands.empty()) {
                auto it = ptrs.find(inst.operands[0]);
                if (it != ptrs.end() && !cands[it->second.cand_idx].disqualified) {
                    const auto ck = static_cast<CastKind>(inst.subop);
                    if (ck == CastKind::BitCast || ck == CastKind::AddrSpaceCast) {
                        auto dst_it = ptrs.find(inst.result_val);
                        if (dst_it == ptrs.end()) {
                            ptrs[inst.result_val] = it->second;
                            changed = true;
                        } else if (dst_it->second.cand_idx != it->second.cand_idx) {
                            cands[dst_it->second.cand_idx].disqualified = true;
                            cands[it->second.cand_idx].disqualified = true;
                        } else if (it->second.max_off > dst_it->second.max_off) {
                            dst_it->second.max_off = it->second.max_off;
                            changed = true;
                        }
                    } else {
                        cands[it->second.cand_idx].disqualified = true;
                    }
                }
            } else if (inst.op == InstOp::Gep && inst.operands.size() >= 2) {
                auto it = ptrs.find(inst.operands[0]);
                if (it != ptrs.end() && !cands[it->second.cand_idx].disqualified) {
                    uint64_t max_off = it->second.max_off;
                    uint32_t cur_ty = inst.explicit_type_id;
                    bool ok = true;
                    // By-value resource arrays have a declared extent and check the final offset at the load.
                    const bool resource = cands[it->second.cand_idx].resource_array;
                    for (size_t k = 1; k < inst.operands.size() && ok && !resource; ++k) {
                        const AirValue *iv = get_value(mod, &cur_fn, inst.operands[k]);
                        const bool is_const =
                            (iv && (iv->kind == ValueKind::ConstInt || iv->kind == ValueKind::ConstNull));
                        const int64_t cidx =
                            (iv && iv->kind == ValueKind::ConstInt) ? static_cast<int64_t>(iv->int_val) : 0;
                        if (k == 1) {
                            const uint64_t stride = mod.type_size_bytes(cur_ty);
                            if (!is_const || cidx < 0) {
                                ok = false;
                            } else {
                                max_off += static_cast<uint64_t>(cidx) * stride;
                            }
                        } else if (cur_ty < mod.types.size()) {
                            const AirType &t = mod.types[cur_ty];
                            if (t.kind == TypeKind::Struct) {
                                if (!is_const || cidx < 0 || static_cast<size_t>(cidx) >= t.fields.size()) {
                                    ok = false;
                                } else {
                                    max_off += mod.struct_field_offset(cur_ty, static_cast<uint32_t>(cidx));
                                    cur_ty = t.fields[static_cast<size_t>(cidx)];
                                }
                            } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                                const uint64_t stride = mod.type_size_bytes(t.elem_type);
                                if (is_const) {
                                    if (cidx < 0) {
                                        ok = false;
                                    } else {
                                        max_off += static_cast<uint64_t>(cidx) * stride;
                                    }
                                } else if (t.num_elems > 0u && stride > 0u) {
                                    max_off += static_cast<uint64_t>(t.num_elems - 1u) * stride;
                                } else {
                                    ok = false;
                                }
                                cur_ty = t.elem_type;
                            } else {
                                ok = false;
                            }
                        } else {
                            ok = false;
                        }
                        if (max_off >= NV_HW_CBUF_MAX_BYTES) {
                            ok = false;
                        }
                    }
                    if (ok) {
                        auto dst_it = ptrs.find(inst.result_val);
                        if (dst_it == ptrs.end()) {
                            ptrs[inst.result_val] = HwCbufDerived {it->second.cand_idx, max_off};
                            changed = true;
                        } else if (dst_it->second.cand_idx != it->second.cand_idx) {
                            cands[dst_it->second.cand_idx].disqualified = true;
                            cands[it->second.cand_idx].disqualified = true;
                        } else if (max_off > dst_it->second.max_off) {
                            dst_it->second.max_off = max_off;
                            changed = true;
                        }
                    } else {
                        cands[it->second.cand_idx].disqualified = true;
                    }
                }
            } else if (inst.op == InstOp::Select && inst.operands.size() >= 3) {
                auto it1 = ptrs.find(inst.operands[1]);
                auto it2 = ptrs.find(inst.operands[2]);
                if (it1 != ptrs.end() &&
                    it2 != ptrs.end() &&
                    it1->second.cand_idx == it2->second.cand_idx &&
                    !cands[it1->second.cand_idx].disqualified) {
                    const uint64_t max_off = std::max(it1->second.max_off, it2->second.max_off);
                    auto dst_it = ptrs.find(inst.result_val);
                    if (dst_it == ptrs.end() || max_off > dst_it->second.max_off) {
                        ptrs[inst.result_val] = HwCbufDerived {it1->second.cand_idx, max_off};
                        changed = true;
                    }
                }
            } else if (inst.op == InstOp::Phi && !inst.operands.empty()) {
                bool all_in = true;
                size_t common_cand = 0;
                uint64_t max_off = 0;
                for (size_t oi = 0; oi < inst.operands.size(); ++oi) {
                    auto it = ptrs.find(inst.operands[oi]);
                    if (it == ptrs.end() || cands[it->second.cand_idx].disqualified) {
                        all_in = false;
                        break;
                    }
                    if (oi == 0) {
                        common_cand = it->second.cand_idx;
                    } else if (it->second.cand_idx != common_cand) {
                        all_in = false;
                        break;
                    }
                    if (it->second.max_off > max_off) {
                        max_off = it->second.max_off;
                    }
                }
                if (all_in) {
                    auto dst_it = ptrs.find(inst.result_val);
                    if (dst_it == ptrs.end() || max_off > dst_it->second.max_off) {
                        ptrs[inst.result_val] = HwCbufDerived {common_cand, max_off};
                        changed = true;
                    }
                }
            }
        }
        if (!changed) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        for (const auto &kv : ptrs) {
            cands[kv.second.cand_idx].disqualified = true;
        }
        return;
    }

    for (const auto &inst : cur_fn.insts) {
        if (inst.op == InstOp::Load && !inst.operands.empty()) {
            auto it = ptrs.find(inst.operands[0]);
            if (it != ptrs.end() && !cands[it->second.cand_idx].disqualified) {
                const uint64_t load_sz = mod.type_size_bytes(inst.type_id);
                const uint64_t end_off = it->second.max_off + load_sz;
                if (cands[it->second.cand_idx].resource_array && !is_pointer_type(mod, inst.type_id)) {
                    cands[it->second.cand_idx].disqualified = true;
                } else if (inst.is_volatile || inst.atomic_ordering || !load_sz || end_off > NV_HW_CBUF_MAX_BYTES) {
                    cands[it->second.cand_idx].disqualified = true;
                } else if (is_aggregate_type(mod, inst.type_id)) {
                    std::vector<uint32_t> leaf_tys;
                    flatten_agg_leaves(mod, inst.type_id, leaf_tys);
                    for (uint32_t lty : leaf_tys) {
                        if (value_num_components(mod, lty) > 4u) {
                            cands[it->second.cand_idx].disqualified = true;
                            break;
                        }
                    }
                } else if (value_num_components(mod, inst.type_id) > 4u) {
                    cands[it->second.cand_idx].disqualified = true;
                }
                if (!cands[it->second.cand_idx].disqualified && end_off > cands[it->second.cand_idx].max_end) {
                    cands[it->second.cand_idx].max_end = end_off;
                }
            }
            continue;
        }
        if (inst.op == InstOp::Gep || inst.op == InstOp::Cast) {
            continue;
        }
        if (inst.op == InstOp::Select) {
            if (ptrs.count(inst.result_val)) {
                continue;
            }
            for (size_t oi = 1; oi < inst.operands.size(); ++oi) {
                auto it = ptrs.find(inst.operands[oi]);
                if (it != ptrs.end()) {
                    cands[it->second.cand_idx].disqualified = true;
                }
            }
            continue;
        }
        if (inst.op == InstOp::Phi) {
            auto res_it = ptrs.find(inst.result_val);
            if (res_it != ptrs.end()) {
                bool ok = true;
                for (uint32_t opv : inst.operands) {
                    auto it = ptrs.find(opv);
                    if (it == ptrs.end() ||
                        it->second.cand_idx != res_it->second.cand_idx ||
                        it->second.max_off > res_it->second.max_off) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    continue;
                }
                cands[res_it->second.cand_idx].disqualified = true;
            }
            for (uint32_t opv : inst.operands) {
                auto it = ptrs.find(opv);
                if (it != ptrs.end()) {
                    cands[it->second.cand_idx].disqualified = true;
                }
            }
            continue;
        }
        if (inst.op == InstOp::Call && !inst.operands.empty()) {
            bool any_arg_in_ptrs = false;
            for (size_t oi = 1; oi < inst.operands.size(); ++oi) {
                if (ptrs.count(inst.operands[oi])) {
                    any_arg_in_ptrs = true;
                    break;
                }
            }
            if (!any_arg_in_ptrs) {
                continue;
            }
            const AirValue *cv = get_value(mod, &cur_fn, inst.operands[0]);
            const std::string &cn = cv ? cv->name : "";
            if (is_memory_marker(cn)) {
                continue;
            }
            if (cv && cv->kind == ValueKind::Function && cv->func_index < mod.functions.size()) {
                const AirFunction &callee = mod.functions[cv->func_index];
                if (!callee.is_declaration && callee.arg_vals.size() >= (inst.operands.size() - 1u)) {
                    std::unordered_map<uint32_t, HwCbufDerived> callee_ptrs;
                    std::vector<uint64_t> pushed_keys;
                    bool rec_ok = true;
                    for (size_t oi = 1; oi < inst.operands.size(); ++oi) {
                        auto it = ptrs.find(inst.operands[oi]);
                        if (it == ptrs.end() || cands[it->second.cand_idx].disqualified) {
                            continue;
                        }
                        const uint32_t param_idx = static_cast<uint32_t>(oi - 1u);
                        const uint64_t vkey = (static_cast<uint64_t>(cv->func_index) << 32) |
                                              (static_cast<uint64_t>(param_idx) << 16) |
                                              static_cast<uint64_t>(it->second.cand_idx & UINT16_MAX);
                        if (active_stack.count(vkey)) {
                            cands[it->second.cand_idx].disqualified = true;
                            rec_ok = false;
                            break;
                        }
                        auto vit = visited_max_off.find(vkey);
                        if (vit != visited_max_off.end() && vit->second >= it->second.max_off) {
                            continue;
                        }
                        visited_max_off[vkey] = it->second.max_off;
                        callee_ptrs[callee.arg_vals[param_idx]] = it->second;
                        pushed_keys.push_back(vkey);
                    }
                    if (rec_ok && !callee_ptrs.empty()) {
                        for (uint64_t k : pushed_keys) {
                            active_stack.insert(k);
                        }
                        analyze_hw_cbuf_fn(callee, callee_ptrs, cands, active_stack, visited_max_off, depth + 1);
                        for (uint64_t k : pushed_keys) {
                            active_stack.erase(k);
                        }
                    }
                    continue;
                }
            }
        }
        for (uint32_t opv : inst.operands) {
            auto it = ptrs.find(opv);
            if (it != ptrs.end()) {
                cands[it->second.cand_idx].disqualified = true;
            }
        }
    }
}

void AirToNirConverter::analyze_hw_cbuf_args(const std::unordered_map<uint32_t, const AirArgDesc *> &by_arg) {
    if (is_inlined) {
        return;
    }
    std::vector<HwCbufCand> cands;
    std::unordered_set<uint32_t> used_slots;
    for (uint32_t i = 0; i < fn.arg_vals.size(); ++i) {
        const uint32_t vid = fn.arg_vals[i];
        const AirValue *av = get_value(mod, &fn, vid);
        const uint32_t ty_id = av ? av->type_id : kInvalidId;
        const AirArgDesc *ad = by_arg.count(i) ? by_arg.at(i) : nullptr;
        if (ad && (ad->unused || ad->disabled)) {
            continue;
        }
        const auto sem = graphics_arg_semantic(mod, ty_id, ad);
        const uint32_t loc = ad ? ad->location_index : i;
        if ((sem == ArgSemantic::Texture || sem == ArgSemantic::Sampler) &&
            mod.get_param_attr(fn.param_attr_id, i + 1u).is_byval) {
            cands.push_back({vid, loc, 0ULL, false, true});
            continue;
        }
        if (sem != ArgSemantic::Buffer || (opts && opts->disable_hw_cbufs)) {
            continue;
        }
        const uint32_t aspace = (ad && ad->address_space)
                                    ? ad->address_space
                                    : ((ty_id < mod.types.size() && (mod.types[ty_id].kind == TypeKind::Pointer ||
                                                                     mod.types[ty_id].kind == TypeKind::OpaquePointer))
                                           ? mod.types[ty_id].addrspace
                                           : kAddrSpaceDevice);
        if (aspace != kAddrSpaceConstant) {
            continue;
        }
        if (ad && ad->array_size > 1u) {
            continue;
        }
        if (loc >= NV_ROOT_CBUF_MAX_BUFFERS || !used_slots.insert(loc).second) {
            continue;
        }
        cands.push_back({vid, loc, 0ULL, false});
    }
    if (cands.empty()) {
        return;
    }

    std::unordered_map<uint32_t, HwCbufDerived> ptrs;
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        ptrs[cands[ci].arg_vid] = HwCbufDerived {ci, 0ULL};
    }
    std::unordered_set<uint64_t> active_stack;
    std::unordered_map<uint64_t, uint64_t> visited_max_off;
    analyze_hw_cbuf_fn(fn, ptrs, cands, active_stack, visited_max_off, 0);

    for (const auto &c : cands) {
        if (c.disqualified)
            continue;
        if (c.resource_array) {
            hw_cbuf_ptrs[c.arg_vid] = HwCbufPtr {NV_ROOT_CBUF_INDEX};
            continue;
        }
        if (c.max_end == 0u || refl.num_hw_cbufs >= NV_MAX_HW_CBUFS) {
            continue;
        }
        const uint8_t idx = refl.num_hw_cbufs++;
        const uint8_t bank = static_cast<uint8_t>(1u + idx);
        refl.hw_cbuf_slots[idx] = static_cast<uint8_t>(c.slot);
        refl.hw_cbuf_max_bytes[idx] = static_cast<uint32_t>(c.max_end);
        hw_cbuf_ptrs[c.arg_vid] = HwCbufPtr {bank, static_cast<uint32_t>(c.max_end)};
    }
}

void AirToNirConverter::promote_constant_tables() {
    if (ep.stage != NVAIR_STAGE_COMPUTE || !rodata_pool || promotable_alloca_types.empty())
        return;

    // Smaller arrays are normally scalarized. Keep the original AIR access qualifiers until the proof is complete.
    constexpr unsigned kMinTableWords = 16;
    struct Table {
        unsigned length;
        std::vector<uint32_t> words;
        bool indexed = false;
    };
    std::map<uint32_t, Table> tables;
    for (const auto &[root, type] : promotable_alloca_types) {
        if (!glsl_type_is_array(type) || glsl_get_length(type) < kMinTableWords)
            continue;
        const auto it = alloca_paths.find(root);
        if (it == alloca_paths.end() || it->second.cur_air_ty >= mod.types.size())
            continue;
        const auto &storage = mod.types[it->second.cur_air_ty];
        const auto element = it->second.is_counted_array ? it->second.cur_air_ty : storage.elem_type;
        if (element >= mod.types.size())
            continue;
        const auto &elem = mod.types[element];
        if (elem.kind == TypeKind::Float || (elem.kind == TypeKind::Integer && elem.bit_width == 32))
            tables.emplace(root, Table {glsl_get_length(type), {}});
    }
    if (tables.empty())
        return;

    // Only direct, ordered initialization in the entry block dominates every subsequent indexed read.
    for (const auto &block : fn.blocks) {
        for (auto ii : block.insts) {
            const auto &inst = fn.insts[ii];
            if (inst.operands.empty() || inst.op == InstOp::Gep || lifetime_only_casts.count(inst.result_val))
                continue;
            auto path = alloca_paths.find(inst.operands.front());
            if (path == alloca_paths.end())
                continue;
            auto it = tables.find(path->second.root_alloca);
            if (it == tables.end())
                continue;
            const auto &steps = path->second.steps;
            if (inst.is_volatile || inst.atomic_ordering || steps.size() != 1) {
                tables.erase(it);
                continue;
            }
            auto &table = it->second;
            const auto &step = steps.front();
            if (inst.op == InstOp::Load && step.kind == AllocaStep::ArrayDyn && table.words.size() == table.length) {
                table.indexed = true;
                continue;
            }
            if (inst.op != InstOp::Store ||
                &block != &fn.blocks.front() ||
                step.kind != AllocaStep::ArrayConst ||
                step.idx != table.words.size() ||
                step.idx >= table.length) {
                tables.erase(it);
                continue;
            }
            const auto *v = get_value(mod, &fn, inst.operands[1]);
            if (v && (v->kind == ValueKind::ConstInt || v->kind == ValueKind::ConstNull))
                table.words.push_back(static_cast<uint32_t>(v->int_val));
            else if (v && v->kind == ValueKind::ConstFloat)
                table.words.push_back(static_cast<uint32_t>(v->float_bits));
            else
                tables.erase(it);
        }
    }
    for (const auto &[root, table] : tables) {
        const size_t bytes = table.words.size() * sizeof(uint32_t);
        const size_t offset = rodata_pool->size();
        if (!table.indexed || offset > kMaxSectionBytes || bytes > kMaxSectionBytes - offset)
            continue;
        constant_tables.emplace(root, ConstantTable {static_cast<uint32_t>(offset), table.length});
        rodata_pool->resize(offset + bytes);
        std::memcpy(rodata_pool->data() + offset, table.words.data(), bytes);
    }
}

void AirToNirConverter::find_escaped_allocas(bool analyze_spills) {
    std::unordered_set<uint32_t> scratch_only;
    std::unordered_map<uint32_t, const glsl_type *> candidate_types;
    for (const auto &inst : fn.insts) {
        if (inst.op != InstOp::Alloca) {
            continue;
        }
        const uint32_t elem_ty = inst.explicit_type_id;
        uint64_t count = 1;
        bool const_count = true;
        if (!inst.operands.empty()) {
            const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
            if (cv && cv->kind == ValueKind::ConstInt && cv->int_val > 0 && cv->int_val <= 4096) {
                count = cv->int_val;
            } else {
                const_count = false;
            }
        }
        const glsl_type *elem_gt = const_count ? air_type_to_glsl_full(mod, elem_ty) : nullptr;
        if (!elem_gt) {
            escaped_allocas.insert(inst.result_val);
            continue;
        }
        const glsl_type *var_gt = (count > 1) ? glsl_array_type(elem_gt, static_cast<unsigned>(count), 0) : elem_gt;
        candidate_types[inst.result_val] = var_gt;
        AllocaPath root;
        root.root_alloca = inst.result_val;
        root.cur_air_ty = elem_ty;
        root.is_counted_array = (count > 1);
        alloca_paths[inst.result_val] = std::move(root);
    }
    if (alloca_paths.empty()) {
        return;
    }

    // Identify bitcasts/addrspacecasts consumed solely by lifetime/dbg/invariant no-op intrinsics.
    std::unordered_map<uint32_t, bool> cast_is_noop;
    for (const auto &inst : fn.insts) {
        if (inst.op == InstOp::Cast && (static_cast<CastKind>(inst.subop) == CastKind::BitCast ||
                                        static_cast<CastKind>(inst.subop) == CastKind::AddrSpaceCast)) {
            cast_is_noop[inst.result_val] = true;
        }
    }
    for (const auto &inst : fn.insts) {
        bool is_noop_call = false;
        if (inst.op == InstOp::Call && !inst.operands.empty()) {
            const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
            const std::string &cn = cv ? cv->name : "";
            if (is_memory_marker(cn)) {
                is_noop_call = true;
            }
        }
        for (size_t oi = 0; oi < inst.operands.size(); ++oi) {
            auto cit = cast_is_noop.find(inst.operands[oi]);
            if (cit != cast_is_noop.end() && !is_noop_call) {
                cit->second = false;
            }
        }
    }

    // Fixed-point trace GEPs and layout-preserving pointer casts derived from candidate allocas.
    for (int pass = 0; pass < 8; ++pass) {
        bool changed = false;
        for (const auto &inst : fn.insts) {
            if (inst.op == InstOp::Cast &&
                !inst.operands.empty() &&
                !alloca_paths.count(inst.result_val) &&
                !(cast_is_noop.count(inst.result_val) && cast_is_noop[inst.result_val])) {
                const auto ck = static_cast<CastKind>(inst.subop);
                if (ck == CastKind::AddrSpaceCast || ck == CastKind::BitCast) {
                    auto bit = alloca_paths.find(inst.operands[0]);
                    if (bit != alloca_paths.end() && !escaped_allocas.count(bit->second.root_alloca)) {
                        const AllocaPath &base = bit->second;
                        if (ck == CastKind::AddrSpaceCast) {
                            alloca_paths[inst.result_val] = base;
                            changed = true;
                            continue;
                        }
                        if (inst.type_id < mod.types.size() &&
                            mod.types[inst.type_id].kind == TypeKind::OpaquePointer) {
                            alloca_paths[inst.result_val] = base;
                            changed = true;
                            continue;
                        }
                        if (inst.type_id < mod.types.size() && mod.types[inst.type_id].kind == TypeKind::Pointer) {
                            const uint32_t de = mod.types[inst.type_id].elem_type;
                            if (de < mod.types.size()) {
                                if (!base.is_counted_array &&
                                    !is_aggregate_type(mod, base.cur_air_ty) &&
                                    !is_aggregate_type(mod, de) &&
                                    scalar_bit_size(mod, de) == scalar_bit_size(mod, base.cur_air_ty) &&
                                    value_num_components(mod, de) == value_num_components(mod, base.cur_air_ty)) {
                                    AllocaPath derived = base;
                                    derived.cur_air_ty = de;
                                    alloca_paths[inst.result_val] = std::move(derived);
                                    changed = true;
                                    continue;
                                }
                                if (!base.is_counted_array && base.cur_air_ty < mod.types.size()) {
                                    const AirType &ct = mod.types[base.cur_air_ty];
                                    if (is_aggregate_type(mod, base.cur_air_ty) &&
                                        mod.types[de].kind == TypeKind::Integer) {
                                        scratch_only.insert(base.root_alloca);
                                        alloca_paths[inst.result_val] = base;
                                        changed = true;
                                        continue;
                                    }
                                    if ((ct.kind == TypeKind::Array ||
                                         (ct.kind == TypeKind::Vector && ct.num_elems <= 16)) &&
                                        ct.elem_type == de) {
                                        AllocaPath derived = base;
                                        derived.cur_air_ty = de;
                                        derived.is_counted_array = true;
                                        alloca_paths[inst.result_val] = std::move(derived);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if (inst.op != InstOp::Gep || inst.operands.size() < 2) {
                continue;
            }
            if (alloca_paths.count(inst.result_val)) {
                continue;
            }
            auto bit = alloca_paths.find(inst.operands[0]);
            if (bit == alloca_paths.end()) {
                continue;
            }
            const AllocaPath &base = bit->second;
            if (escaped_allocas.count(base.root_alloca)) {
                continue;
            }
            if (inst.explicit_type_id != base.cur_air_ty) {
                escaped_allocas.insert(base.root_alloca);
                continue;
            }

            AllocaPath derived = base;
            bool ok = true;
            for (size_t oi = 1; oi < inst.operands.size(); ++oi) {
                const uint32_t idx_vid = inst.operands[oi];
                const AirValue *iv = get_value(mod, &fn, idx_vid);
                const bool is_const = (iv && (iv->kind == ValueKind::ConstInt || iv->kind == ValueKind::ConstNull));
                const int64_t cval = (iv && iv->kind == ValueKind::ConstInt) ? static_cast<int64_t>(iv->int_val) : 0;

                if (oi == 1) {
                    if (derived.is_counted_array) {
                        AllocaStep st;
                        if (is_const && cval >= 0) {
                            st.kind = AllocaStep::ArrayConst;
                            st.idx = static_cast<uint32_t>(cval);
                        } else {
                            st.kind = AllocaStep::ArrayDyn;
                            st.idx = idx_vid;
                        }
                        derived.steps.push_back(st);
                        derived.is_counted_array = false;
                    } else if (!is_const || cval != 0) {
                        ok = false;
                        break;
                    }
                } else {
                    if (derived.cur_air_ty >= mod.types.size()) {
                        ok = false;
                        break;
                    }
                    const AirType &ct = mod.types[derived.cur_air_ty];
                    if (ct.kind == TypeKind::Struct) {
                        if (!is_const || cval < 0 || static_cast<size_t>(cval) >= ct.fields.size()) {
                            ok = false;
                            break;
                        }
                        derived.steps.push_back(AllocaStep {AllocaStep::StructField, static_cast<uint32_t>(cval)});
                        derived.cur_air_ty = ct.fields[static_cast<size_t>(cval)];
                    } else if (ct.kind == TypeKind::Array) {
                        AllocaStep st;
                        if (is_const && cval >= 0 && static_cast<uint64_t>(cval) < ct.num_elems) {
                            st.kind = AllocaStep::ArrayConst;
                            st.idx = static_cast<uint32_t>(cval);
                        } else {
                            st.kind = AllocaStep::ArrayDyn;
                            st.idx = idx_vid;
                        }
                        derived.steps.push_back(st);
                        derived.cur_air_ty = ct.elem_type;
                    } else if (ct.kind == TypeKind::Vector && ct.num_elems <= 16) {
                        AllocaStep st;
                        if (is_const && cval >= 0 && static_cast<uint64_t>(cval) < ct.num_elems) {
                            st.kind = AllocaStep::ArrayConst;
                            st.idx = static_cast<uint32_t>(cval);
                        } else {
                            st.kind = AllocaStep::ArrayDyn;
                            st.idx = idx_vid;
                        }
                        derived.steps.push_back(st);
                        derived.cur_air_ty = ct.elem_type;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                alloca_paths[inst.result_val] = std::move(derived);
                changed = true;
            } else {
                escaped_allocas.insert(base.root_alloca);
            }
        }
        if (!changed) {
            break;
        }
    }

    for (const auto &inst : fn.insts) {
        for (size_t oi = 0; oi < inst.operands.size(); ++oi) {
            const uint32_t opv = inst.operands[oi];
            auto pit = alloca_paths.find(opv);
            if (pit == alloca_paths.end()) {
                continue;
            }
            const AllocaPath &path = pit->second;
            if (escaped_allocas.count(path.root_alloca)) {
                continue;
            }
            if (inst.op == InstOp::Gep && oi == 0) {
                if (!alloca_paths.count(inst.result_val)) {
                    escaped_allocas.insert(path.root_alloca);
                }
            } else if ((inst.op == InstOp::Load || inst.op == InstOp::Store) && oi == 0) {
                const bool store = inst.op == InstOp::Store;
                const auto *value =
                    store && inst.operands.size() == 2 ? get_value(mod, &fn, inst.operands[1]) : nullptr;
                const auto type = store ? (value ? value->type_id : kInvalidId) : inst.type_id;
                if (type >= mod.types.size()) {
                    escaped_allocas.insert(path.root_alloca);
                } else if (is_aggregate_type(mod, path.cur_air_ty)) {
                    constexpr size_t kMaxPromotedLeaves = 32;
                    if (type != path.cur_air_ty) {
                        if (store && mod.type_size_bytes(type) <= mod.type_size_bytes(path.cur_air_ty))
                            scratch_only.insert(path.root_alloca);
                        else
                            escaped_allocas.insert(path.root_alloca);
                    } else if (agg_leaf_count(mod, type) > kMaxPromotedLeaves) {
                        scratch_only.insert(path.root_alloca);
                    }
                } else if (store &&
                           is_pointer_type(mod, path.cur_air_ty) &&
                           !is_pointer_type(mod, type) &&
                           mod.type_size_bytes(type) <= mod.type_size_bytes(path.cur_air_ty)) {
                    scratch_only.insert(path.root_alloca);
                } else if (is_aggregate_type(mod, type) ||
                           scalar_bit_size(mod, type) != scalar_bit_size(mod, path.cur_air_ty) ||
                           value_num_components(mod, type) != value_num_components(mod, path.cur_air_ty)) {
                    escaped_allocas.insert(path.root_alloca);
                }
            } else if (inst.op == InstOp::Cast && oi == 0 && alloca_paths.count(inst.result_val)) {
                // Propagated layout-preserving cast.
            } else if (inst.op == InstOp::Cast &&
                       oi == 0 &&
                       cast_is_noop.count(inst.result_val) &&
                       cast_is_noop[inst.result_val]) {
                lifetime_only_casts.insert(inst.result_val);
            } else if (inst.op == InstOp::Call && !inst.operands.empty()) {
                const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
                const std::string &cn = cv ? cv->name : "";
                if (is_memory_marker(cn))
                    continue;
                if (is_memory_copy_or_fill(cn) && (oi == 1 || oi == 2)) {
                    if (memory_intrinsic_bytes(mod, fn, inst) <= mod.type_size_bytes(path.cur_air_ty))
                        scratch_only.insert(path.root_alloca);
                    else
                        escaped_allocas.insert(path.root_alloca);
                    continue;
                }
                if (analyze_spills &&
                    opv == path.root_alloca &&
                    !path.is_counted_array &&
                    resolve_module_call(cn).function)
                    scratch_only.insert(path.root_alloca);
                else
                    escaped_allocas.insert(path.root_alloca);
            } else {
                escaped_allocas.insert(path.root_alloca);
            }
        }
    }

    if (analyze_spills)
        propagate_pointer_spills();
    for (auto it = alloca_paths.begin(); it != alloca_paths.end();) {
        if (escaped_allocas.count(it->second.root_alloca) || scratch_only.count(it->second.root_alloca))
            it = alloca_paths.erase(it);
        else
            ++it;
    }
    for (const auto &kv : candidate_types) {
        if (!escaped_allocas.count(kv.first) && !scratch_only.count(kv.first)) {
            promotable_alloca_types[kv.first] = kv.second;
        }
    }
    // Only suppress casts whose source actually survived promotion.
    for (auto it = lifetime_only_casts.begin(); it != lifetime_only_casts.end();) {
        bool keep = false;
        for (const auto &inst : fn.insts) {
            if (inst.result_val == *it && !inst.operands.empty() && alloca_paths.count(inst.operands[0])) {
                keep = true;
                break;
            }
        }
        if (!keep) {
            it = lifetime_only_casts.erase(it);
        } else {
            ++it;
        }
    }
}

void AirToNirConverter::propagate_pointer_spills() {
    const bool opencl = opts && opts->opencl_mode;
    if ((!opencl && (ep.stage != NVAIR_STAGE_FRAGMENT || stage_in_vars.empty())) ||
        alloca_paths.empty() ||
        fn.blocks.empty()) {
        return;
    }

    using Spills = std::unordered_map<uint32_t, uint32_t>;
    auto whole_slot = [&](uint32_t ptr, const AllocaPath &path) {
        if (escaped_allocas.count(path.root_alloca) || path.is_counted_array || path.cur_air_ty >= mod.types.size())
            return false;
        const auto kind = mod.types[path.cur_air_ty].kind;
        const bool pointer = kind == TypeKind::Pointer || kind == TypeKind::OpaquePointer;
        if (opencl)
            return path.steps.empty() && (pointer || is_aggregate_type(mod, path.cur_air_ty));
        return ptr == path.root_alloca && pointer;
    };
    auto store_source = [&](const Spills &spills, uint32_t src) {
        if (opencl)
            return src;
        if (auto reload = spills.find(src); reload != spills.end() && !alloca_paths.count(src))
            return reload->second;
        return stage_in_vars.count(src) ? src : kInvalidId;
    };
    auto transfer = [&](const AirBasicBlock &block, Spills &spills, bool bindLoads) {
        for (uint32_t ii : block.insts) {
            const AirInst &inst = fn.insts[ii];
            if (inst.op == InstOp::Call && !inst.operands.empty()) {
                const auto *callee = get_value(mod, &fn, inst.operands.front());
                if (callee && is_memory_marker(callee->name))
                    continue;
                // A helper or memory intrinsic may overwrite a scratch slot through an alias.
                for (size_t i = 1; i < inst.operands.size(); ++i)
                    if (auto it = alloca_paths.find(inst.operands[i]); it != alloca_paths.end())
                        spills.erase(it->second.root_alloca);
                continue;
            }
            if ((inst.op != InstOp::Store && inst.op != InstOp::Load) || inst.operands.empty()) {
                continue;
            }
            const uint32_t ptr = inst.operands[0];
            auto it = alloca_paths.find(ptr);
            if (it == alloca_paths.end()) {
                continue;
            }
            const AllocaPath &path = it->second;
            if (inst.op == InstOp::Store) {
                spills.erase(path.root_alloca);
            }
            if (inst.is_volatile || inst.atomic_ordering || !whole_slot(ptr, path))
                continue;
            const TypeKind kind = mod.types[path.cur_air_ty].kind;
            if (inst.op == InstOp::Store && inst.operands.size() == 2) {
                const uint32_t src = inst.operands[1];
                const AirValue *val = get_value(mod, &fn, src);
                if (!val || val->type_id >= mod.types.size())
                    continue;
                // GEP reconstructs a typed pointer even when the spill slot is opaque.
                const auto &stored = mod.types[val->type_id];
                const bool inferred = kind == TypeKind::OpaquePointer &&
                                      stored.kind == TypeKind::Pointer &&
                                      stored.addrspace == mod.types[path.cur_air_ty].addrspace;
                if (val->type_id != path.cur_air_ty && !inferred)
                    continue;
                if (const auto source = store_source(spills, src); source != kInvalidId)
                    spills[path.root_alloca] = source;
            } else if (inst.op == InstOp::Load && inst.type_id == path.cur_air_ty) {
                auto src = spills.find(path.root_alloca);
                if (src != spills.end()) {
                    // A re-spill copies the loaded value even if its original slot is overwritten.
                    const uint32_t input = src->second;
                    if (!opencl)
                        spills[inst.result_val] = input;
                    if (bindLoads)
                        pointer_reload_sources[inst.result_val] = input;
                }
            }
        }
    };

    // Bind a reload only if every reachable predecessor, including back edges, agrees on its source.
    std::vector<Spills> incoming(fn.blocks.size());
    std::vector<bool> reached(fn.blocks.size());
    std::vector<uint32_t> pending {0u};
    reached[0] = true;
    while (!pending.empty()) {
        const uint32_t bi = pending.back();
        pending.pop_back();
        Spills out = incoming[bi];
        transfer(fn.blocks[bi], out, false);
        for (uint32_t succ : fn.blocks[bi].succs) {
            Spills &in = incoming[succ];
            if (!reached[succ]) {
                reached[succ] = true;
                in = out;
                pending.push_back(succ);
                continue;
            }
            const size_t count = in.size();
            for (auto it = in.begin(); it != in.end();) {
                auto src = out.find(it->first);
                if (src == out.end() || src->second != it->second) {
                    it = in.erase(it);
                } else {
                    ++it;
                }
            }
            if (in.size() != count) {
                pending.push_back(succ);
            }
        }
    }
    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        if (reached[bi]) {
            transfer(fn.blocks[bi], incoming[bi], true);
        }
    }
}

unsigned StageInRef::checked_components(const AirModule &mod, uint32_t type_id) const {
    if (!var || scalar == TypeKind::Void || type_id >= mod.types.size())
        return 0;
    const auto &type = mod.types[type_id];
    const bool vector = type.kind == TypeKind::Vector;
    const uint64_t count = vector ? type.num_elems : 1;
    const unsigned width = glsl_get_components(var->type);
    if (!count || comp_offset >= width || count > width - comp_offset || (vector && type.elem_type >= mod.types.size()))
        return 0;
    const auto &element = vector ? mod.types[type.elem_type] : type;
    if (element.kind != scalar || (scalar == TypeKind::Integer && element.bit_width != integer_bits))
        return 0;
    return static_cast<unsigned>(count);
}

static bool advance_stage_input(StageInRef &ref, const AirValue *index, uint64_t lanes = UINT64_MAX) {
    if (!index || (index->kind != ValueKind::ConstInt && index->kind != ValueKind::ConstNull))
        return false;
    const uint64_t component = index->kind == ValueKind::ConstInt ? index->int_val : 0;
    const unsigned width = glsl_get_components(ref.var->type);
    if (component >= lanes || ref.comp_offset >= width || component >= width - ref.comp_offset)
        return false;
    ref.comp_offset += static_cast<uint32_t>(component);
    return true;
}

static bool stage_input_gep(const AirModule &mod, const AirFunction &fn, const AirInst &inst, StageInRef &ref) {
    if (inst.explicit_type_id >= mod.types.size() || inst.operands.size() < 2)
        return false;
    const auto &type = mod.types[inst.explicit_type_id];
    const AirValue *outer = get_value(mod, &fn, inst.operands[1]);
    const bool integer_lane = ref.integer_bits && ref.integer_bits <= glsl_get_bit_size(glsl_uint_type());
    if ((ref.scalar != TypeKind::Float && ref.scalar != TypeKind::Half && !integer_lane) ||
        !ref.checked_components(mod, inst.explicit_type_id))
        return false;
    if (type.kind != TypeKind::Vector)
        return inst.operands.size() == 2 && advance_stage_input(ref, outer);

    // The first index steps by whole vectors. Only a lane of the current vector is proven.
    if (!outer || (outer->kind != ValueKind::ConstNull && (outer->kind != ValueKind::ConstInt || outer->int_val)))
        return false;
    if (inst.operands.size() == 2)
        return true;
    return inst.operands.size() == 3 && advance_stage_input(ref, get_value(mod, &fn, inst.operands[2]), type.num_elems);
}

StageInRef AirToNirConverter::stage_input_alias(const AirInst &inst) const {
    const size_t first = inst.op == InstOp::Select ? 1u : 0u;
    if (inst.operands.size() <= first)
        return {};
    uint32_t source = inst.operands[first];
    if (inst.op == InstOp::Load) {
        auto stored = pointer_reload_sources.find(inst.result_val);
        if (stored == pointer_reload_sources.end())
            return {};
        source = stored->second;
    }
    auto it = stage_in_vars.find(source);
    if (it == stage_in_vars.end() || !it->second.var)
        return {};
    StageInRef ref = it->second;
    switch (inst.op) {
    case InstOp::Gep:
        return stage_input_gep(mod, fn, inst, ref) ? ref : StageInRef {};
    case InstOp::Freeze:
    case InstOp::Cast:
    case InstOp::Load:
        return ref;
    case InstOp::Select:
    case InstOp::Phi:
        for (size_t i = first + 1; i < inst.operands.size(); ++i) {
            auto other = stage_in_vars.find(inst.operands[i]);
            if (other == stage_in_vars.end() || other->second != ref)
                return {};
        }
        return ref;
    default:
        return {};
    }
}

void AirToNirConverter::bind_stage_arguments(const AirInst &inst, AirToNirConverter &sub) const {
    sub.is_inlined = true;
    sub.inline_caller = this;
    sub.inline_call = &inst;
    sub.inline_depth = inline_depth + 1u;
    sub.linked_units = linked_units;
    for (size_t k = 0; k < sub.fn.arg_vals.size() && k + 1 < inst.operands.size(); ++k) {
        const uint32_t arg = inst.operands[k + 1];
        const uint32_t param = sub.fn.arg_vals[k];
        if (auto input = stage_in_vars.find(arg); input != stage_in_vars.end())
            sub.stage_in_vars[param] = input->second;
        if (auto agg = stage_aggregate_fields.find(arg); agg != stage_aggregate_fields.end())
            sub.stage_aggregate_fields[param] = agg->second;
    }
}

bool AirToNirConverter::stage_call_result(const AirInst &inst, StageFields &fields) const {
    fields.reset();
    if (inst.result_val == kInvalidId)
        return true;
    if (inst.type_id >= mod.types.size())
        return false;
    if (is_aggregate_type(mod, inst.type_id)) {
        std::vector<uint32_t> leaves;
        flatten_agg_leaves(mod, inst.type_id, leaves);
        if (std::none_of(leaves.begin(), leaves.end(), [&](uint32_t type) { return is_pointer_type(mod, type); }))
            return true;
    } else if (!is_pointer_type(mod, inst.type_id)) {
        return true;
    }

    // Trace actual return operands before lowering. A handle argument alone says nothing about the result.
    const auto *callee = get_value(mod, &fn, inst.operands.front());
    if (!callee || callee->kind != ValueKind::Function)
        return false;
    const auto target = resolve_module_call(callee->name);
    if (!target.function)
        return false;
    AirToNirConverter sub(*target.module, ep, *target.function, target.options, nir, b.impl, refl, err, target_sm);
    bind_stage_arguments(inst, sub);
    sub.find_escaped_allocas();
    return sub.propagate_stage_inputs(&fields);
}

bool AirToNirConverter::propagate_stage_inputs(StageFields *returned) {
    if (stage_in_vars.empty() && stage_aggregate_fields.empty())
        return true;

    // Reach every use, including back edges, before emitting any address arithmetic.
    std::unordered_map<uint32_t, std::vector<const AirInst *>> users;
    std::unordered_map<uint32_t, std::vector<uint32_t>> reloads;
    for (const auto &inst : fn.insts) {
        for (uint32_t op : inst.operands)
            users[op].push_back(&inst);
        if (inst.op == InstOp::Load && !inst.operands.empty()) {
            auto slot = alloca_paths.find(inst.operands.front());
            if (slot != alloca_paths.end())
                reloads[slot->second.root_alloca].push_back(inst.result_val);
        }
    }

    auto fields_of = [&](uint32_t id) {
        if (auto agg = stage_aggregate_fields.find(id); agg != stage_aggregate_fields.end())
            return agg->second;
        return StageFields {stage_in_vars.count(id)};
    };
    std::vector<const AirInst *> pending;
    std::unordered_set<const AirInst *> queued;
    auto enqueue_users = [&](uint32_t id) {
        for (const auto *user : users[id])
            if (queued.insert(user).second)
                pending.push_back(user);
    };
    for (const auto &input : stage_in_vars)
        enqueue_users(input.first);
    for (const auto &input : stage_aggregate_fields)
        enqueue_users(input.first);
    auto track = [&](uint32_t id, StageInRef ref) {
        auto [it, fresh] = stage_in_vars.try_emplace(id, ref);
        if (fresh || (!it->second.var && ref.var)) {
            it->second = ref;
            enqueue_users(id);
        }
    };
    while (!pending.empty()) {
        const AirInst &inst = *pending.back();
        pending.pop_back();
        queued.erase(&inst);
        auto fields = fields_of(inst.operands.front());
        switch (inst.op) {
        case InstOp::Load:
            // A varying load consumes the handle and produces ordinary numeric data.
            continue;
        case InstOp::Store: {
            if (inst.operands.size() != 2 || fields.any() || inst.is_volatile || inst.atomic_ordering)
                return false;
            const auto slot = alloca_paths.find(inst.operands[0]);
            if (slot == alloca_paths.end() ||
                slot->second.root_alloca != inst.operands[0] ||
                slot->second.is_counted_array ||
                slot->second.cur_air_ty >= mod.types.size())
                return false;
            const auto kind = mod.types[slot->second.cur_air_ty].kind;
            if (kind != TypeKind::Pointer && kind != TypeKind::OpaquePointer)
                return false;
            for (uint32_t load : reloads[slot->second.root_alloca])
                track(load, {});
            continue;
        }
        case InstOp::Ret:
            if (!is_inlined)
                return false;
            if (returned)
                *returned |= fields;
            continue;
        case InstOp::Call:
            if (fields.any() || !stage_call_result(inst, fields))
                return false;
            break;
        case InstOp::InsertVal:
        case InstOp::ExtractVal: {
            const bool insert = inst.op == InstOp::InsertVal;
            const auto *base = get_value(mod, &fn, inst.operands.front());
            if (!base || (insert && inst.operands.size() != 2))
                return false;
            size_t first, count;
            uint32_t member;
            agg_path_leaf_range(mod, base->type_id, inst.indices, first, count, member);
            if (member >= mod.types.size() || !count || first >= kMaxAggLeaves || count > kMaxAggLeaves - first)
                return false;
            const auto range = (~StageFields {} >> (kMaxAggLeaves - count)) << first;
            if (insert)
                fields = (fields & ~range) | ((fields_of(inst.operands[1]) << first) & range);
            else
                fields = (fields & range) >> first;
            break;
        }
        case InstOp::Cast:
            if (static_cast<CastKind>(inst.subop) != CastKind::BitCast &&
                static_cast<CastKind>(inst.subop) != CastKind::AddrSpaceCast)
                return false;
            break;
        case InstOp::Gep:
        case InstOp::Freeze:
            break;
        case InstOp::Select:
        case InstOp::Phi:
            for (size_t i = 1; i < inst.operands.size(); ++i)
                fields |= fields_of(inst.operands[i]);
            break;
        default:
            return false;
        }
        if (fields.none())
            continue;
        if (inst.result_val == kInvalidId || inst.type_id >= mod.types.size())
            return false;
        const auto &ty = mod.types[inst.type_id];
        if (is_aggregate_type(mod, inst.type_id)) {
            if (agg_leaf_count(mod, inst.type_id) >= kMaxAggLeaves)
                return false;
            auto &known = stage_aggregate_fields[inst.result_val];
            if ((fields & ~known).any()) {
                known |= fields;
                enqueue_users(inst.result_val);
            }
        } else if (ty.kind == TypeKind::Pointer || ty.kind == TypeKind::OpaquePointer) {
            track(inst.result_val, stage_input_alias(inst));
        } else {
            return false;
        }
    }
    return true;
}

static bool append_pointer_sources(const AirInst &inst, std::vector<uint32_t> &pending) {
    const auto &a = inst.operands;
    if (!a.empty() && (inst.op == InstOp::Gep ||
                       inst.op == InstOp::Freeze ||
                       (inst.op == InstOp::Cast && (static_cast<CastKind>(inst.subop) == CastKind::BitCast ||
                                                    static_cast<CastKind>(inst.subop) == CastKind::AddrSpaceCast))))
        pending.push_back(a[0]);
    else if (inst.op == InstOp::Select && a.size() == 3)
        pending.insert(pending.end(), a.begin() + 1, a.end());
    else if (inst.op == InstOp::Phi && !a.empty())
        pending.insert(pending.end(), a.begin(), a.end());
    else
        return false;
    return true;
}

const NVAirBinding *AirToNirConverter::direct_buffer_binding(uint32_t id) const {
    // Follow only direct pointer edges. A null arm has no storage and adds no competing root.
    struct Frame {
        InlineTarget scope;
        const AirInst *call;
        std::vector<uint32_t> pending {};
        std::unordered_set<uint32_t> seen {};
    };
    std::deque<Frame> stack;
    for (auto *ctx = this; ctx; ctx = ctx->inline_caller)
        stack.push_front({{&ctx->mod, &ctx->fn, ctx->opts}, ctx->inline_call});
    stack.back().pending.push_back(id);
    uint32_t root = kInvalidId;
    while (!stack.empty()) {
        auto &[scope, call, pending, seen] = stack.back();
        if (pending.empty()) {
            stack.pop_back();
            continue;
        }
        const auto vid = pending.back();
        pending.pop_back();
        if (!seen.insert(vid).second)
            continue;
        const auto *v = get_value(*scope.module, scope.function, vid);
        if (!v || !is_pointer_type(*scope.module, v->type_id))
            return nullptr;
        if (v->kind == ValueKind::ConstNull)
            continue;
        if (v->kind == ValueKind::Argument) {
            if (call) {
                const size_t arg = static_cast<size_t>(v->arg_index) + 1;
                if (stack.size() < 2 || arg >= call->operands.size())
                    return nullptr;
                stack[stack.size() - 2].pending.push_back(call->operands[arg]);
            } else {
                if (root != kInvalidId && root != v->arg_index)
                    return nullptr;
                root = v->arg_index;
            }
            continue;
        }
        if (v->kind != ValueKind::Instruction || v->inst_index >= scope.function->insts.size())
            return nullptr;
        const auto &inst = scope.function->insts[v->inst_index];
        if (append_pointer_sources(inst, pending))
            continue;
        if (inst.op != InstOp::Call || inst.operands.empty())
            return nullptr;
        const auto *callee = get_value(*scope.module, scope.function, inst.operands.front());
        if (!callee || callee->kind != ValueKind::Function)
            return nullptr;
        const auto target = resolve_module_call(callee->name, scope);
        if (!target.function || std::any_of(stack.begin(), stack.end(), [&](const auto &frame) {
                return frame.scope.function == target.function;
            }))
            return nullptr;
        auto &child = stack.emplace_back(Frame {target, &inst});
        for (const auto &ret : target.function->insts)
            if (ret.op == InstOp::Ret && !ret.operands.empty())
                child.pending.push_back(ret.operands.front());
        if (child.pending.empty())
            return nullptr;
    }
    if (root == kInvalidId)
        return nullptr;
    for (unsigned i = 0; i < refl.num_bindings; ++i) {
        const auto &binding = refl.bindings[i];
        if (binding.kind == NVAIR_BINDING_BUFFER &&
            binding.array_size == 1 &&
            binding.slot < NV_ROOT_CBUF_MAX_BUFFERS &&
            binding.arg_index == root)
            return &binding;
    }
    return nullptr;
}

uint64_t AirToNirConverter::scratch_mask(uint32_t vid) {
    if (auto it = scratch_ptr_mask.find(vid); it != scratch_ptr_mask.end())
        return it->second;

    if (scratch_ptr_mask.empty() || !opencl_pointers || !opencl_pointers->values.count(vid))
        return 0;

    // Walk back edges to the assigned regions. An unknown input invalidates the entire union.
    std::vector<uint32_t> pending {vid};
    std::unordered_set<uint32_t> seen;
    uint64_t mask = 0;
    while (!pending.empty()) {
        const auto id = pending.back();
        pending.pop_back();
        if (!seen.insert(id).second)
            continue;
        if (auto it = scratch_ptr_mask.find(id); it != scratch_ptr_mask.end()) {
            mask |= it->second;
            continue;
        }
        auto def = def_inst_map.find(id);
        if (def == def_inst_map.end() || !append_pointer_sources(*def->second, pending))
            return 0;
    }
    if (mask)
        scratch_ptr_mask[vid] = mask;
    return mask;
}

SharedRange AirToNirConverter::shared_range(uint32_t vid) {
    auto found = shared_ranges.find(vid);
    if (found != shared_ranges.end())
        return found->second;

    // Follow back edges once. A merge has an object bound only if every root agrees.
    std::vector<uint32_t> pending {vid};
    std::unordered_set<uint32_t> seen;
    SharedRange result {};
    while (!pending.empty()) {
        const uint32_t id = pending.back();
        pending.pop_back();
        if (!seen.insert(id).second)
            continue;
        if (auto it = shared_ranges.find(id); it != shared_ranges.end()) {
            const auto range = it->second;
            if (range.offset == kInvalidId || (result.offset != kInvalidId && result.offset != range.offset))
                return {};
            result = range;
            continue;
        }
        auto it = def_inst_map.find(id);
        if (it != def_inst_map.end()) {
            if (!append_pointer_sources(*it->second, pending))
                return {};
            continue;
        }
        const auto *v = get_value(mod, &fn, id);
        if (!v)
            return {};
        if (v->kind == ValueKind::ConstExpr) {
            uint32_t base;
            uint64_t offset;
            if (v->expr_op == ConstCast && v->expr_operands.size() >= 3)
                pending.push_back(v->expr_operands[2]);
            else if (decode_const_gep(mod, fn, *v, base, offset))
                pending.push_back(base);
            else
                return {};
            continue;
        }
        if (v->kind != ValueKind::GlobalVar || v->addrspace != kAddrSpaceThreadgroup)
            return {};
        const auto range = shared_global(id);
        if (range.offset == kInvalidId || (result.offset != kInvalidId && result.offset != range.offset))
            return {};
        result = range;
    }
    shared_ranges[vid] = result;
    return result;
}

void AirToNirConverter::analyze_disjoint_buffers() {
    std::unordered_set<uint32_t> roots;
    uint32_t slots = 0;
    bool unknown = opts && opts->num_linked_functions;
    for (uint32_t i = 0; i < refl.num_bindings; ++i) {
        const auto &binding = refl.bindings[i];
        if (nvair_is_indirect_binding(binding.kind) ||
            (binding.kind == NVAIR_BINDING_TEXTURE &&
             (binding.access == NVAIR_ACCESS_WRITE || binding.access == NVAIR_ACCESS_READ_WRITE)))
            unknown = true;
        if (binding.kind == NVAIR_BINDING_THREADGROUP && binding.arg_index < fn.arg_vals.size())
            roots.insert(fn.arg_vals[binding.arg_index]);
        if (binding.kind != NVAIR_BINDING_BUFFER)
            continue;
        const uint32_t bit = 1u << binding.slot;
        if (binding.array_size != 1 || (slots & bit))
            unknown = true;
        slots |= bit;
        if ((refl.writable_buffer_mask & bit) && binding.arg_index < fn.arg_vals.size())
            roots.insert(fn.arg_vals[binding.arg_index]);
    }

    // Every path to a store must terminate in local storage or a checked writable slot.
    std::vector<uint32_t> pending;
    std::unordered_set<uint32_t> active {ep.func_index};
    unknown = unknown || fn_may_write_global_memory(fn, ptr_addrspace, active, 0, &pending);
    while (!unknown && !pending.empty()) {
        const uint32_t vid = pending.back();
        pending.pop_back();
        if (!roots.insert(vid).second)
            continue;
        auto it = def_inst_map.find(vid);
        if (it == def_inst_map.end()) {
            const auto *value = get_value(mod, &fn, vid);
            unknown = !value || value->kind != ValueKind::GlobalVar || value->addrspace != kAddrSpaceThreadgroup;
            continue;
        }
        const auto &inst = *it->second;
        const auto &args = inst.operands;
        if (inst.op == InstOp::Alloca)
            continue;
        if ((inst.op == InstOp::Gep ||
             (inst.op == InstOp::Cast && (static_cast<CastKind>(inst.subop) == CastKind::BitCast ||
                                          static_cast<CastKind>(inst.subop) == CastKind::AddrSpaceCast))) &&
            !args.empty())
            pending.push_back(args.front());
        else if (inst.op == InstOp::Select && args.size() == 3)
            pending.insert(pending.end(), args.begin() + 1, args.end());
        else if (inst.op == InstOp::Phi && !args.empty())
            pending.insert(pending.end(), args.begin(), args.end());
        else
            unknown = true;
    }
    refl.has_untracked_global_writes = unknown;
    if (unknown)
        refl.disjoint_ro_buffer_mask = 0;
    const uint32_t assumed =
        opts && refl.writable_buffer_mask ? opts->assume_disjoint_ro_buffer_mask & refl.disjoint_ro_buffer_mask : 0;
    if (!assumed)
        return;
    for (uint32_t i = 0; i < refl.num_bindings; ++i) {
        const auto &binding = refl.bindings[i];
        if (binding.kind == NVAIR_BINDING_BUFFER &&
            binding.arg_index < fn.arg_vals.size() &&
            (assumed & (1u << binding.slot)))
            readonly_ptrs.insert(fn.arg_vals[binding.arg_index]);
    }
    refl.requires_disjoint_buffers = true;
}

// Follow direct SSA edges and requested aggregate fields, including those beyond the promotion limit.
struct PointerFlow {
    using Path = std::vector<uint32_t>;
    using Leaf = std::pair<uint32_t, Path>;
    struct Node {
        PointerFact fact;
        bool generic = false;
        bool load = false;
        bool handle_bits = false;
        std::vector<Node *> users;

        bool receive(PointerFact source) {
            // A loaded texture inherits texel access independently of the slot's address space and LLVM readonly.
            if (load)
                source = PointerFact {.declared_readonly = source.readonly_texture_array};
            const auto before = fact;
            fact.declared_readonly |= source.declared_readonly;
            fact.readonly_texture_array |= source.readonly_texture_array;
            if (generic && source.space != kInvalidId) {
                if (fact.space == kInvalidId)
                    fact.space = source.space;
                else if (fact.space != source.space)
                    fact.space = kAddrSpaceGeneric;
            }
            return fact != before;
        }
    };
    struct Frame {
        const AirToNirConverter &ctx;
        PointerFacts &facts;
        Frame *parent = nullptr;
        const AirInst *site = nullptr;
        std::map<Leaf, Node> nodes {};
        std::unordered_map<const AirInst *, std::vector<Frame *>> calls {};
    };
    std::deque<Frame> frames;
    std::deque<AirToNirConverter> helpers;
    std::vector<std::pair<Frame *, std::map<Leaf, Node>::iterator>> pending;
    bool track_texture_loads = false;

    Node &request(Frame &frame, uint32_t id, const Path &path) {
        auto [it, created] = frame.nodes.try_emplace({id, path});
        if (created)
            pending.emplace_back(&frame, it);
        return it->second;
    }

    void scan(Frame &frame) {
        const auto &ctx = frame.ctx;
        for (const auto &inst : ctx.fn.insts) {
            if (inst.result_val != kInvalidId && is_pointer_type(ctx.mod, inst.type_id))
                request(frame, inst.result_val, {});
            for (auto id : inst.operands) {
                const auto *v = get_value(ctx.mod, &ctx.fn, id);
                if (v && v->kind != ValueKind::Instruction && is_pointer_type(ctx.mod, v->type_id))
                    request(frame, id, {});
            }
            if (inst.op != InstOp::Call || inst.operands.empty())
                continue;
            auto visit = [&](AirToNirConverter::InlineTarget target, const AirInst &call) {
                if (!target.function)
                    return;
                for (auto *caller = &frame; caller; caller = caller->parent)
                    if (&caller->ctx.fn == target.function)
                        return;
                auto &sub = helpers.emplace_back(*target.module,
                                                 ctx.ep,
                                                 *target.function,
                                                 target.options,
                                                 ctx.nir,
                                                 ctx.b.impl,
                                                 ctx.refl,
                                                 ctx.err,
                                                 ctx.target_sm);
                ctx.bind_stage_arguments(call, sub);
                auto &child =
                    frames.emplace_back(Frame {sub, frame.facts.calls[&call][target.function], &frame, &call});
                frame.calls[&inst].push_back(&child);
                scan(child);
            };
            const auto *callee = get_value(ctx.mod, &ctx.fn, inst.operands.front());
            if (callee && callee->kind == ValueKind::Function) {
                visit(ctx.resolve_module_call(callee->name), inst);
            } else {
                for (const auto &c : ctx.indirect_candidates(inst))
                    visit({c.cmod, c.cfn, c.copts}, *c.call);
            }
        }
    }

    void connect(Frame &frame, const Leaf &leaf, Node &node) {
        const auto &ctx = frame.ctx;
        const auto &[id, path] = leaf;
        const auto *v = get_value(ctx.mod, &ctx.fn, id);
        if (!v)
            return;
        uint32_t type = v->type_id;
        for (auto index : path) {
            if (type >= ctx.mod.types.size())
                return;
            const auto &t = ctx.mod.types[type];
            if (t.kind == TypeKind::Array && index < t.num_elems)
                type = t.elem_type;
            else if (t.kind == TypeKind::Struct && index < t.fields.size())
                type = t.fields[index];
            else
                return;
        }
        // Use the packed AIR bit width, since storage and NIR lanes may include padding.
        if (!is_pointer_type(ctx.mod, type)) {
            if (type >= ctx.mod.types.size())
                return;
            const auto &carrier = ctx.mod.types[type];
            const bool vector = carrier.kind == TypeKind::Vector;
            const auto element = vector ? carrier.elem_type : type;
            const auto lanes = vector ? carrier.num_elems : 1;
            constexpr auto pointer_bits = sizeof(uint64_t) * CHAR_BIT;
            if (element >= ctx.mod.types.size() ||
                lanes > pointer_bits ||
                lanes * ctx.mod.types[element].bit_width != pointer_bits)
                return;
            node.handle_bits = true;
        }
        const auto space = node.handle_bits ? kInvalidId
                           : path.empty()   ? ctx.get_ptr_space(id)
                                            : ctx.mod.types[type].addrspace;
        node.generic = space == kAddrSpaceGeneric;
        node.fact.declared_readonly = space == kAddrSpaceConstant ||
                                      v->is_constant_global ||
                                      ctx.write_protected_ptrs.count(id) ||
                                      ctx.hw_cbuf_ptrs.count(id);
        if (!node.generic)
            node.fact.space = space;
        auto link = [&](Frame &from, uint32_t input, const Path &field) {
            request(from, input, field).users.push_back(&node);
        };
        if (v->kind == ValueKind::Argument && frame.parent) {
            const auto index = v->arg_index + 1u;
            node.fact.declared_readonly |= frame.parent->ctx.readonly_call_argument(*frame.site, index) ||
                                           ctx.mod.get_param_attr(ctx.fn.param_attr_id, index).is_readonly;
            if (index < frame.site->operands.size() && frame.site->operands[index] != kInvalidId)
                link(*frame.parent, frame.site->operands[index], path);
        } else if (v->kind == ValueKind::ConstAggregate && !path.empty() && path.front() < v->elements.size()) {
            link(frame, v->elements[path.front()], Path(path.begin() + 1, path.end()));
        } else if (v->kind == ValueKind::ConstExpr) {
            uint32_t base;
            uint64_t offset;
            if (v->expr_op == ConstCast &&
                v->expr_operands.size() >= 3 &&
                static_cast<CastKind>(v->expr_operands[0]) != CastKind::IntToPtr)
                link(frame, v->expr_operands[2], path);
            else if (decode_const_gep(ctx.mod, ctx.fn, *v, base, offset))
                link(frame, base, path);
            else
                node.fact.space = space;
        } else if (v->kind == ValueKind::Instruction && v->inst_index < ctx.fn.insts.size()) {
            const auto &inst = ctx.fn.insts[v->inst_index];
            const auto &args = inst.operands;
            if (inst.op == InstOp::Call) {
                for (auto *child : frame.calls[&inst])
                    for (const auto &ret : child->ctx.fn.insts)
                        if (ret.op == InstOp::Ret && !ret.operands.empty())
                            link(*child, ret.operands.front(), path);
            } else if (!args.empty() &&
                       ((track_texture_loads && inst.op == InstOp::Load) ||
                        (inst.op == InstOp::Cast && (static_cast<CastKind>(inst.subop) == CastKind::IntToPtr ||
                                                     static_cast<CastKind>(inst.subop) == CastKind::PtrToInt)))) {
                node.fact.space = space;
                node.load = inst.op == InstOp::Load;
                link(frame, args.front(), {});
            } else if (inst.op == InstOp::ExtractVal) {
                auto field = inst.indices;
                field.insert(field.end(), path.begin(), path.end());
                link(frame, args.front(), field);
            } else if (inst.op == InstOp::InsertVal) {
                if (path.size() >= inst.indices.size() &&
                    std::equal(inst.indices.begin(), inst.indices.end(), path.begin()))
                    link(frame, args[1], Path(path.begin() + inst.indices.size(), path.end()));
                else
                    link(frame, args.front(), path);
            } else {
                std::vector<uint32_t> sources;
                if (append_pointer_sources(inst, sources)) {
                    for (auto source : sources)
                        link(frame, source, path);
                } else
                    node.fact.space = space;
            }
        } else
            node.fact.space = space;
    }

    void solve(AirToNirConverter &ctx) {
        auto &entry = frames.emplace_back(Frame {ctx, ctx.pointer_facts});
        for (const auto &[id, fact] : ctx.pointer_facts.values) {
            request(entry, id, {}).fact = fact;
            track_texture_loads |= fact.readonly_texture_array;
        }
        ctx.pointer_facts.values.clear();
        scan(entry);
        std::vector<Node *> work;
        while (!pending.empty()) {
            auto [frame, it] = pending.back();
            pending.pop_back();
            connect(*frame, it->first, it->second);
            work.push_back(&it->second);
        }
        auto propagate = [&] {
            while (!work.empty()) {
                auto *node = work.back();
                work.pop_back();
                for (auto *user : node->users)
                    if (user->receive(node->fact))
                        work.push_back(user);
            }
        };
        propagate();
        // An unseeded cycle contributes an unresolved origin to any later merge.
        for (auto &frame : frames)
            for (auto &[leaf, node] : frame.nodes)
                if (node.fact.space == kInvalidId) {
                    node.fact.space = kAddrSpaceGeneric;
                    work.push_back(&node);
                }
        propagate();
        for (auto &frame : frames)
            for (auto &[leaf, node] : frame.nodes)
                if (leaf.second.empty() && !node.handle_bits && (node.generic || node.fact.declared_readonly))
                    frame.facts.values.emplace(leaf.first, node.fact);
    }
};

void AirToNirConverter::initialize_pointer_provenance() {
    def_inst_map.clear();
    def_inst_map.reserve(fn.insts.size());
    for (const auto &inst : fn.insts) {
        if (inst.result_val != kInvalidId) {
            def_inst_map[inst.result_val] = &inst;
        }
    }
    if (!is_inlined && ep.stage == NVAIR_STAGE_COMPUTE)
        analyze_disjoint_buffers();
    for (const auto &inst : fn.insts) {
        if (inst.op == InstOp::Alloca) {
            if (!promotable_alloca_types.count(inst.result_val)) {
                const uint64_t raw_align = std::max<uint64_t>(
                    {4ULL, mod.type_align_bytes(inst.explicit_type_id), static_cast<uint64_t>(inst.align)});
                uint64_t align = 4ULL;
                while (align < raw_align && align < 64ULL) {
                    align <<= 1;
                }
                const uint32_t clamped = static_cast<uint32_t>(align > 16ULL ? 16ULL : align);
                ptr_max_align[inst.result_val] = clamped;
                ptr_known_align[inst.result_val] = clamped;
            }
        }
    }
}

void AirToNirConverter::propagate_pointer_provenance() {
    initialize_pointer_provenance();
    if (!is_inlined)
        PointerFlow {}.solve(*this);
    for (const auto &[id, fact] : pointer_facts.values) {
        ptr_addrspace[id] = fact.space;
        if (fact.declared_readonly)
            write_protected_ptrs.insert(id);
    }
    // Greatest fixed point for read-only provenance so loop-carried pointer PHIs
    // (p = phi [ro_base, gep(p, stride)]) keep read-only provenance while any mixed
    // non-readonly branch is pruned in the subsequent refinement pass.
    for (int pass = 0; pass < 32; ++pass) {
        bool changed = false;
        for (const auto &inst : fn.insts) {
            if (inst.op == InstOp::Gep && !inst.operands.empty()) {
                if (readonly_ptrs.count(inst.operands[0]) && readonly_ptrs.insert(inst.result_val).second) {
                    changed = true;
                }
                auto hcit = hw_cbuf_ptrs.find(inst.operands[0]);
                if (hcit != hw_cbuf_ptrs.end() && !hw_cbuf_ptrs.count(inst.result_val)) {
                    hw_cbuf_ptrs[inst.result_val] = hcit->second;
                    changed = true;
                }
                ConstGlobalPtr cgp;
                if (resolve_const_global_ptr(inst.operands[0], cgp) && !const_global_ptrs.count(inst.result_val)) {
                    cgp.is_static = false;
                    const_global_ptrs[inst.result_val] = cgp;
                    changed = true;
                }
                changed |= propagate_gep_alignment(inst);
            } else if (inst.op == InstOp::Cast &&
                       !inst.operands.empty() &&
                       (static_cast<CastKind>(inst.subop) == CastKind::BitCast ||
                        static_cast<CastKind>(inst.subop) == CastKind::AddrSpaceCast ||
                        static_cast<CastKind>(inst.subop) == CastKind::IntToPtr)) {
                const auto ck = static_cast<CastKind>(inst.subop);
                if (ck == CastKind::IntToPtr) {
                    const uint32_t ka = compute_int_align(inst.operands[0]);
                    if (ka > 0u) {
                        auto kait = ptr_known_align.find(inst.result_val);
                        if (kait == ptr_known_align.end() || ka < kait->second) {
                            ptr_known_align[inst.result_val] = ka;
                            changed = true;
                        }
                    }
                    if (ka > 0u && ka < 16u && int_derives_from_ptrtoint(inst.operands[0])) {
                        auto mait = ptr_max_align.find(inst.result_val);
                        if (mait == ptr_max_align.end() || ka < mait->second) {
                            ptr_max_align[inst.result_val] = ka;
                            changed = true;
                        }
                    }
                    continue;
                }
                if (readonly_ptrs.count(inst.operands[0]) && readonly_ptrs.insert(inst.result_val).second) {
                    changed = true;
                }
                auto hcit = hw_cbuf_ptrs.find(inst.operands[0]);
                if (hcit != hw_cbuf_ptrs.end() && !hw_cbuf_ptrs.count(inst.result_val)) {
                    hw_cbuf_ptrs[inst.result_val] = hcit->second;
                    changed = true;
                }
                ConstGlobalPtr cgp;
                if (resolve_const_global_ptr(inst.operands[0], cgp) && !const_global_ptrs.count(inst.result_val)) {
                    const_global_ptrs[inst.result_val] = cgp;
                    changed = true;
                }
                const uint32_t ka = get_known_ptr_align(inst.operands[0]);
                if (ka > 0u) {
                    auto kait = ptr_known_align.find(inst.result_val);
                    if (kait == ptr_known_align.end() || ka < kait->second) {
                        ptr_known_align[inst.result_val] = ka;
                        changed = true;
                    }
                }
                const uint32_t ma = get_ptr_max_align(inst.operands[0]);
                if (ma < 16u) {
                    auto mait = ptr_max_align.find(inst.result_val);
                    if (mait == ptr_max_align.end() || ma < mait->second) {
                        ptr_max_align[inst.result_val] = ma;
                        changed = true;
                    }
                }
            } else if (inst.op == InstOp::Freeze && !inst.operands.empty()) {
                if (readonly_ptrs.count(inst.operands[0]))
                    changed |= readonly_ptrs.insert(inst.result_val).second;
            } else if (inst.op == InstOp::Select && inst.operands.size() >= 3) {
                if ((readonly_ptrs.count(inst.operands[1]) || readonly_ptrs.count(inst.operands[2])) &&
                    readonly_ptrs.insert(inst.result_val).second) {
                    changed = true;
                }
                auto hc1 = hw_cbuf_ptrs.find(inst.operands[1]);
                auto hc2 = hw_cbuf_ptrs.find(inst.operands[2]);
                if (hc1 != hw_cbuf_ptrs.end() &&
                    hc2 != hw_cbuf_ptrs.end() &&
                    hc1->second.bank == hc2->second.bank &&
                    !hw_cbuf_ptrs.count(inst.result_val)) {
                    hw_cbuf_ptrs[inst.result_val] = hc1->second;
                    changed = true;
                }
                const uint32_t ka1 = get_known_ptr_align(inst.operands[1]);
                const uint32_t ka2 = get_known_ptr_align(inst.operands[2]);
                if (ka1 > 0u && ka2 > 0u) {
                    const uint32_t ka = std::min(ka1, ka2);
                    auto kait = ptr_known_align.find(inst.result_val);
                    if (kait == ptr_known_align.end() || ka < kait->second) {
                        ptr_known_align[inst.result_val] = ka;
                        changed = true;
                    }
                }
                const uint32_t ma = std::min(get_ptr_max_align(inst.operands[1]), get_ptr_max_align(inst.operands[2]));
                if (ma < 16u) {
                    auto mait = ptr_max_align.find(inst.result_val);
                    if (mait == ptr_max_align.end() || ma < mait->second) {
                        ptr_max_align[inst.result_val] = ma;
                        changed = true;
                    }
                }
            } else if (inst.op == InstOp::Phi && !inst.operands.empty()) {
                bool any_ro = false;
                bool all_ka = true;
                bool all_hc = true;
                uint32_t phi_ka = 16u;
                uint32_t phi_ma = 16u;
                HwCbufPtr phi_hc {};
                for (size_t oi = 0; oi < inst.operands.size(); ++oi) {
                    const uint32_t opv = inst.operands[oi];
                    if (readonly_ptrs.count(opv)) {
                        any_ro = true;
                    }
                    auto hcit = hw_cbuf_ptrs.find(opv);
                    if (hcit == hw_cbuf_ptrs.end()) {
                        all_hc = false;
                    } else if (oi == 0) {
                        phi_hc = hcit->second;
                    } else if (hcit->second.bank != phi_hc.bank) {
                        all_hc = false;
                    }
                    const uint32_t oka = get_known_ptr_align(opv);
                    if (oka == 0u) {
                        all_ka = false;
                    } else {
                        phi_ka = std::min(phi_ka, oka);
                    }
                    phi_ma = std::min(phi_ma, get_ptr_max_align(opv));
                }
                if (any_ro && readonly_ptrs.insert(inst.result_val).second) {
                    changed = true;
                }
                if (all_hc && !hw_cbuf_ptrs.count(inst.result_val)) {
                    hw_cbuf_ptrs[inst.result_val] = phi_hc;
                    changed = true;
                }
                if (all_ka) {
                    auto kait = ptr_known_align.find(inst.result_val);
                    if (kait == ptr_known_align.end() || phi_ka < kait->second) {
                        ptr_known_align[inst.result_val] = phi_ka;
                        changed = true;
                    }
                }
                if (phi_ma < 16u) {
                    auto mait = ptr_max_align.find(inst.result_val);
                    if (mait == ptr_max_align.end() || phi_ma < mait->second) {
                        ptr_max_align[inst.result_val] = phi_ma;
                        changed = true;
                    }
                }
            }
        }
        if (!changed) {
            break;
        }
    }
    if (readonly_ptrs.empty())
        return;
    // Escapes revoke reorderability without changing the address space or access permissions.
    std::vector<uint32_t> written_worklist;
    for (const auto &inst : fn.insts) {
        if ((inst.op == InstOp::Store || inst.op == InstOp::AtomicRmw || inst.op == InstOp::CmpXchg) &&
            !inst.operands.empty()) {
            written_worklist.push_back(inst.operands[0]);
            if (inst.op == InstOp::Store && inst.operands.size() > 1)
                written_worklist.push_back(inst.operands[1]);
        } else if (inst.op == InstOp::Cast &&
                   static_cast<CastKind>(inst.subop) == CastKind::PtrToInt &&
                   !inst.operands.empty()) {
            written_worklist.push_back(inst.operands[0]);
        } else if (inst.op == InstOp::Call && inst.operands.size() >= 2) {
            const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
            if (cv && (cv->name.find("llvm.memcpy.") == 0 ||
                       cv->name.find("llvm.memmove.") == 0 ||
                       cv->name.find("llvm.memset.") == 0 ||
                       cv->name.find("air.atomic.") == 0)) {
                written_worklist.push_back(inst.operands[1]);
                if (cv->name.find(".cmpxchg.") != std::string::npos && inst.operands.size() >= 3) {
                    written_worklist.push_back(inst.operands[2]);
                }
            } else if (cv && (is_sincos(cv->name) ||
                              cv->name.find("air.store.") == 0 ||
                              cv->name.find("air.simdgroup_matrix_8x8_store") == 0)) {
                if (inst.operands.size() >= 3) {
                    written_worklist.push_back(inst.operands[2]);
                }
            } else {
                const auto target =
                    cv && cv->kind == ValueKind::Function ? resolve_module_call(cv->name) : InlineTarget {};
                if (!target.function || target.module != &mod) {
                    if (!cv ||
                        cv->kind != ValueKind::Function ||
                        target.function ||
                        (!cv->name.starts_with("air.") && !cv->name.starts_with("llvm.")))
                        written_worklist.insert(written_worklist.end(), inst.operands.begin() + 1, inst.operands.end());
                } else {
                    const auto &callee = *target.function;
                    for (size_t oi = 1; oi < inst.operands.size(); ++oi) {
                        const uint32_t arg_vid = inst.operands[oi];
                        const size_t k = oi - 1u;
                        if (!readonly_ptrs.count(arg_vid) || k >= callee.arg_vals.size()) {
                            written_worklist.push_back(arg_vid);
                            continue;
                        }
                        std::unordered_set<uint64_t> active_pairs;
                        const uint64_t key =
                            (static_cast<uint64_t>(&callee - mod.functions.data()) << 32) | static_cast<uint32_t>(k);
                        active_pairs.insert(key);
                        if (fn_param_may_be_written_or_escape(callee, callee.arg_vals[k], active_pairs, 1)) {
                            written_worklist.push_back(arg_vid);
                        }
                    }
                }
            }
        }
    }
    std::unordered_set<uint32_t> written_roots;
    while (!written_worklist.empty()) {
        const uint32_t vid = written_worklist.back();
        written_worklist.pop_back();
        if (!written_roots.insert(vid).second) {
            continue;
        }
        readonly_ptrs.erase(vid);
        auto dit = def_inst_map.find(vid);
        if (dit == def_inst_map.end()) {
            continue;
        }
        const AirInst *di = dit->second;
        if (di->op == InstOp::InsertVal || di->op == InstOp::ExtractVal)
            written_worklist.insert(written_worklist.end(), di->operands.begin(), di->operands.end());
        else
            append_pointer_sources(*di, written_worklist);
    }

    // Mixed PHIs can invalidate an entire loop of optimistic candidates.
    std::vector<uint32_t> sources;
    bool changed;
    do {
        changed = false;
        for (const auto &inst : fn.insts) {
            if (!readonly_ptrs.count(inst.result_val))
                continue;
            sources.clear();
            if (append_pointer_sources(inst, sources) &&
                std::any_of(sources.begin(), sources.end(), [&](uint32_t id) { return !readonly_ptrs.count(id); })) {
                readonly_ptrs.erase(inst.result_val);
                changed = true;
            }
        }
    } while (changed);
}

}
