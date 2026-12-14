//
// air_lower_compute.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

namespace nvair {

void AirToNirConverter::emit_inline_return(const AirInst &inst) {
    if (inst.operands.empty()) {
        return;
    }
    const uint32_t rv = inst.operands[0];
    const AirValue *v = get_value(mod, &fn, rv);
    if (v && is_aggregate_type(mod, v->type_id)) {
        AggValue av = get_agg_val(rv);
        if (!inline_ret_agg_vars.empty()) {
            for (size_t i = 0; i < av.fields.size() && i < inline_ret_agg_vars.size(); ++i) {
                store_var_typed(&b, inline_ret_agg_vars[i], av.fields[i]);
            }
            if (inline_ret_agg_meta.empty()) {
                inline_ret_agg_meta = av.meta;
            } else {
                for (size_t i = 0; i < inline_ret_agg_meta.size() && i < av.meta.size(); ++i) {
                    inline_ret_agg_meta[i] = merge_leaf_meta(inline_ret_agg_meta[i], av.meta[i]);
                }
            }
        } else {
            inline_ret_agg = std::move(av);
            inline_has_ret_agg = true;
        }
        return;
    }
    const AggLeafMeta rm = capture_leaf_meta(rv);
    if (!inline_has_ret_meta) {
        inline_ret_meta = rm;
        inline_has_ret_meta = true;
    } else {
        inline_ret_meta = merge_leaf_meta(inline_ret_meta, rm);
    }
    nir_def *d = get_val(rv);
    if (inline_ret_var) {
        store_var_typed(&b, inline_ret_var, d);
    } else {
        inline_ret_def = d;
    }
}

std::string AirToNirConverter::strip_visible_fn_suffix(const std::string &name) {
    static const char *const kSuffixes[] {
        ".MTL_VISIBLE_FN_REF",
        ".MTL_INTERSECTION_FN_REF",
    };
    for (const char *sfx : kSuffixes) {
        const size_t slen = std::strlen(sfx);
        if (name.size() > slen && name.compare(name.size() - slen, slen, sfx) == 0) {
            return name.substr(0, name.size() - slen);
        }
    }
    return name;
}

void AirToNirConverter::inline_resolved_callee(const AirInst &inst,
                                               const AirModule &callee_mod,
                                               const AirFunction &callee,
                                               const NVAirCompileOptions *callee_opts,
                                               nir_variable *ext_ret_var,
                                               const std::vector<nir_variable *> *ext_ret_agg_vars,
                                               const std::vector<nir_def *> *pre_args,
                                               const std::vector<AggValue> *pre_agg_args) {
    const bool same_module = (&callee_mod == &mod);
    AirToNirConverter sub(callee_mod, ep, callee, callee_opts, nir, b.impl, refl, err);
    sub.is_inlined = true;
    sub.inline_depth = inline_depth + 1u;
    sub.target_sm = target_sm;
    sub.linked_units = linked_units;
    sub.scratch_cursor = scratch_cursor;
    sub.scratch_layout = scratch_layout;
    sub.rodata_pool = rodata_pool;
    if (same_module) {
        sub.shared_global_offsets = shared_global_offsets;
        sub.const_global_bytes = const_global_bytes;
        sub.defined_func_const_globals = defined_func_const_globals;
        sub.const_global_temp_vars = const_global_temp_vars;
        sub.const_global_rodata_offsets = const_global_rodata_offsets;
    } else {
        sub.init_and_eval_const_globals();
    }

    // Materialize all caller arguments on this->b before syncing sub.b.cursor so defs precede sub's body.
    const size_t nargs = callee.arg_vals.size();
    std::vector<nir_def *> resolved_args(nargs, nullptr);
    std::vector<AggValue> resolved_aggs(nargs);
    for (size_t k = 0; k < nargs; ++k) {
        const uint32_t param_vid = callee.arg_vals[k];
        const AirValue *pv = get_value(callee_mod, &callee, param_vid);
        const uint32_t param_ty = pv ? pv->type_id : kInvalidId;
        const bool has_op = (1u + k < inst.operands.size());
        const uint32_t op_vid = has_op ? inst.operands[1u + k] : kInvalidId;

        if (is_aggregate_type(callee_mod, param_ty)) {
            if (pre_agg_args && k < pre_agg_args->size()) {
                resolved_aggs[k] = (*pre_agg_args)[k];
            } else if (has_op) {
                resolved_aggs[k] = get_agg_val(op_vid);
            }
        } else {
            resolved_args[k] = (pre_args && k < pre_args->size() && (*pre_args)[k])
                                   ? (*pre_args)[k]
                                   : (has_op ? get_val(op_vid) : make_zero_def(&b, callee_mod, param_ty));
        }
    }

    sub.b.cursor = b.cursor;
    for (size_t k = 0; k < nargs; ++k) {
        const uint32_t param_vid = callee.arg_vals[k];
        const AirValue *pv = get_value(callee_mod, &callee, param_vid);
        const uint32_t param_ty = pv ? pv->type_id : kInvalidId;
        const bool has_op = (1u + k < inst.operands.size());
        const uint32_t op_vid = has_op ? inst.operands[1u + k] : kInvalidId;

        if (is_aggregate_type(callee_mod, param_ty)) {
            if (sub.multi_block) {
                sub.create_cross_var(param_vid, param_ty);
            }
            sub.bind_agg(param_vid, resolved_aggs[k]);
        } else {
            if (sub.multi_block) {
                sub.create_cross_var(param_vid, param_ty);
            }
            sub.bind_val(param_vid, resolved_args[k]);
            if (has_op) {
                sub.ptr_addrspace[param_vid] = get_ptr_space(op_vid);
                const uint32_t ma = get_ptr_max_align(op_vid);
                if (ma < 16u) {
                    sub.ptr_max_align[param_vid] = ma;
                }
                const AirParamAttr cs_pa = mod.get_param_attr(inst.param_attr_id, static_cast<uint32_t>(k + 1u));
                const AirParamAttr fn_pa =
                    callee_mod.get_param_attr(callee.param_attr_id, static_cast<uint32_t>(k + 1u));
                const uint32_t ka_raw = std::max({get_known_ptr_align(op_vid), cs_pa.align, fn_pa.align});
                if (ka_raw > 0u) {
                    sub.ptr_known_align[param_vid] = std::min<uint32_t>(std::min<uint32_t>(ka_raw, 16u), ma);
                }
                if (readonly_ptrs.count(op_vid)) {
                    sub.readonly_ptrs.insert(param_vid);
                }
                if (same_module) {
                    auto hcit = hw_cbuf_ptrs.find(op_vid);
                    if (hcit != hw_cbuf_ptrs.end()) {
                        sub.hw_cbuf_ptrs[param_vid] = hcit->second;
                    }
                    ConstGlobalPtr cgp;
                    if (resolve_const_global_ptr(op_vid, cgp)) {
                        sub.const_global_ptrs[param_vid] = cgp;
                    }
                }
                auto tit = handle_tex_slot.find(op_vid);
                if (tit != handle_tex_slot.end()) {
                    sub.handle_tex_slot[param_vid] = tit->second;
                }
                auto sit = handle_samp_slot.find(op_vid);
                if (sit != handle_samp_slot.end()) {
                    sub.handle_samp_slot[param_vid] = sit->second;
                }
                auto ivit = stage_in_vars.find(op_vid);
                if (ivit != stage_in_vars.end()) {
                    sub.stage_in_vars[param_vid] = ivit->second;
                }
                auto smit = scratch_ptr_mask.find(op_vid);
                if (smit != scratch_ptr_mask.end()) {
                    sub.scratch_ptr_mask[param_vid] = smit->second;
                }
            }
        }
    }

    const bool has_ret = (inst.result_val != kInvalidId &&
                          inst.type_id < mod.types.size() &&
                          mod.types[inst.type_id].kind != TypeKind::Void);
    const bool use_ext_ret = (ext_ret_var != nullptr) || (ext_ret_agg_vars != nullptr && !ext_ret_agg_vars->empty());
    if (has_ret) {
        if (use_ext_ret) {
            sub.inline_ret_var = ext_ret_var;
            if (ext_ret_agg_vars) {
                sub.inline_ret_agg_vars = *ext_ret_agg_vars;
            }
        } else if (sub.multi_block) {
            if (is_aggregate_type(mod, inst.type_id)) {
                std::vector<uint32_t> leaf_tys;
                flatten_agg_leaves(mod, inst.type_id, leaf_tys);
                for (uint32_t lty : leaf_tys) {
                    nir_variable *v = nir_local_variable_create(b.impl, air_type_to_glsl(mod, lty), "ret_agg");
                    store_var_typed(&sub.b, v, make_zero_def(&sub.b, mod, lty));
                    sub.inline_ret_agg_vars.push_back(v);
                }
            } else {
                sub.inline_ret_var = nir_local_variable_create(b.impl, air_type_to_glsl(mod, inst.type_id), "ret_tmp");
                store_var_typed(&sub.b, sub.inline_ret_var, make_zero_def(&sub.b, mod, inst.type_id));
            }
        }
    }

    sub.run_body();
    b.cursor = sub.b.cursor;
    scratch_cursor = sub.scratch_cursor;
    if (same_module) {
        shared_global_offsets = std::move(sub.shared_global_offsets);
        const_global_temp_vars = std::move(sub.const_global_temp_vars);
        const_global_rodata_offsets = std::move(sub.const_global_rodata_offsets);
    }

    if (has_ret && !use_ext_ret) {
        if (is_aggregate_type(mod, inst.type_id)) {
            AggValue av;
            if (!sub.inline_ret_agg_vars.empty()) {
                for (nir_variable *v : sub.inline_ret_agg_vars) {
                    av.fields.push_back(nir_load_var(&b, v));
                }
                av.meta = std::move(sub.inline_ret_agg_meta);
            } else if (sub.inline_has_ret_agg) {
                av = std::move(sub.inline_ret_agg);
            }
            bind_agg(inst.result_val, av);
        } else {
            nir_def *rd = sub.inline_ret_var ? nir_load_var(&b, sub.inline_ret_var) : sub.inline_ret_def;
            if (!rd) {
                rd = make_zero_def(&b, mod, inst.type_id);
            }
            if (sub.inline_has_ret_meta) {
                apply_leaf_meta(inst.result_val, sub.inline_ret_meta);
            }
            bind_val(inst.result_val, rd);
        }
    }
}

bool AirToNirConverter::air_type_shape_compatible(const AirModule &mod_a,
                                                  uint32_t ty_a,
                                                  const AirModule &mod_b,
                                                  uint32_t ty_b) {
    const bool agg_a = is_aggregate_type(mod_a, ty_a);
    const bool agg_b = is_aggregate_type(mod_b, ty_b);
    if (agg_a != agg_b) {
        return false;
    }
    if (agg_a) {
        std::vector<uint32_t> la, lb;
        flatten_agg_leaves(mod_a, ty_a, la);
        flatten_agg_leaves(mod_b, ty_b, lb);
        if (la.size() != lb.size()) {
            return false;
        }
        for (size_t i = 0; i < la.size(); ++i) {
            if (value_num_components(mod_a, la[i]) != value_num_components(mod_b, lb[i]) ||
                scalar_bit_size(mod_a, la[i]) != scalar_bit_size(mod_b, lb[i]) ||
                is_float_type(mod_a, la[i]) != is_float_type(mod_b, lb[i])) {
                return false;
            }
        }
        return true;
    }
    return value_num_components(mod_a, ty_a) == value_num_components(mod_b, ty_b) &&
           scalar_bit_size(mod_a, ty_a) == scalar_bit_size(mod_b, ty_b) &&
           is_float_type(mod_a, ty_a) == is_float_type(mod_b, ty_b);
}

bool AirToNirConverter::callee_matches_indirect_call(const AirInst &inst,
                                                     const AirModule &callee_mod,
                                                     const AirFunction &callee) const {
    if (callee.is_declaration || callee.blocks.empty() || &callee == &fn) {
        return false;
    }
    const size_t call_argc = inst.operands.size() > 0 ? (inst.operands.size() - 1) : 0;
    if (callee.arg_vals.size() != call_argc) {
        return false;
    }
    uint32_t callee_ret_ty = kInvalidId;
    if (callee.func_type_id < callee_mod.types.size() &&
        callee_mod.types[callee.func_type_id].kind == TypeKind::Function) {
        callee_ret_ty = callee_mod.types[callee.func_type_id].ret_type;
    }
    const bool call_void = (inst.type_id >= mod.types.size() || mod.types[inst.type_id].kind == TypeKind::Void);
    const bool callee_void =
        (callee_ret_ty >= callee_mod.types.size() || callee_mod.types[callee_ret_ty].kind == TypeKind::Void);
    if (call_void != callee_void) {
        return false;
    }
    if (!call_void && !air_type_shape_compatible(mod, inst.type_id, callee_mod, callee_ret_ty)) {
        return false;
    }
    for (size_t k = 0; k < call_argc; ++k) {
        const AirValue *ov = get_value(mod, &fn, inst.operands[1 + k]);
        const AirValue *pv = get_value(callee_mod, &callee, callee.arg_vals[k]);
        if (!ov || !pv) {
            continue;
        }
        if (!air_type_shape_compatible(mod, ov->type_id, callee_mod, pv->type_id)) {
            return false;
        }
    }
    return true;
}

bool AirToNirConverter::try_lower_indirect_call(const AirInst &inst) {
    if (inline_depth >= 16u) {
        return false;
    }
    struct IndirectCand {
        uint32_t id;
        uint32_t alt_id;
        const AirModule *cmod;
        const AirFunction *cfn;
        const NVAirCompileOptions *copts;
    };
    std::vector<IndirectCand> cands;
    std::unordered_set<uint32_t> seen_ids;

    if (linked_units) {
        for (const auto &unit : *linked_units) {
            const uint32_t id32 = static_cast<uint32_t>(unit.function_id);
            if (id32 == 0u || seen_ids.count(id32)) {
                continue;
            }
            const AirFunction *picked = nullptr;
            const std::string base = strip_visible_fn_suffix(unit.name);
            for (const auto &f : unit.mod.functions) {
                if (!f.is_declaration &&
                    !f.blocks.empty() &&
                    (unit.name.empty() || f.name == unit.name || f.name == base)) {
                    picked = &f;
                    break;
                }
            }
            if (picked && callee_matches_indirect_call(inst, unit.mod, *picked)) {
                seen_ids.insert(id32);
                cands.push_back(IndirectCand {id32, 0u, &unit.mod, picked, &unit.opts});
            }
        }
    }
    for (const auto &f : mod.functions) {
        if (!callee_matches_indirect_call(inst, mod, f)) {
            continue;
        }
        if (f.name.rfind("air.", 0) == 0 || f.name.rfind("llvm.", 0) == 0) {
            continue;
        }
        const uint32_t id_name =
            static_cast<uint32_t>(nvair_visible_function_id(f.name.c_str(),
                                                            nullptr,
                                                            0u,
                                                            opts ? opts->function_constants : nullptr,
                                                            opts ? opts->num_function_constants : 0u));
        const uint32_t id_bc =
            mod.source_bitcode
                ? static_cast<uint32_t>(nvair_visible_function_id(f.name.c_str(),
                                                                  mod.source_bitcode,
                                                                  mod.source_bitcode_size,
                                                                  opts ? opts->function_constants : nullptr,
                                                                  opts ? opts->num_function_constants : 0u))
                : id_name;
        const bool new_bc = seen_ids.insert(id_bc).second;
        const bool new_name = (id_name != id_bc) && seen_ids.insert(id_name).second;
        if (new_bc || new_name) {
            const uint32_t primary = new_bc ? id_bc : id_name;
            const uint32_t secondary = (new_bc && new_name) ? id_name : 0u;
            cands.push_back(IndirectCand {primary, secondary, &mod, &f, opts});
        }
    }

    const bool has_ret = (inst.result_val != kInvalidId &&
                          inst.type_id < mod.types.size() &&
                          mod.types[inst.type_id].kind != TypeKind::Void);
    if (cands.empty()) {
        if (has_ret) {
            if (is_aggregate_type(mod, inst.type_id)) {
                AggValue zero_agg;
                materialize_const_agg(nullptr, inst.type_id, zero_agg);
                bind_agg(inst.result_val, zero_agg);
            } else {
                bind_val(inst.result_val, make_zero_def(&b, mod, inst.type_id));
            }
        }
        return true;
    }

    nir_variable *ret_var = nullptr;
    std::vector<nir_variable *> ret_agg_vars;
    if (has_ret) {
        if (is_aggregate_type(mod, inst.type_id)) {
            std::vector<uint32_t> leaf_tys;
            flatten_agg_leaves(mod, inst.type_id, leaf_tys);
            for (uint32_t lty : leaf_tys) {
                nir_variable *v = nir_local_variable_create(b.impl, air_type_to_glsl(mod, lty), "vft_ret_agg");
                store_var_typed(&b, v, make_zero_def(&b, mod, lty));
                ret_agg_vars.push_back(v);
            }
        } else {
            ret_var = nir_local_variable_create(b.impl, air_type_to_glsl(mod, inst.type_id), "vft_ret");
            store_var_typed(&b, ret_var, make_zero_def(&b, mod, inst.type_id));
        }
    }

    // Materialize all arguments in the dominating block so sibling branches never share non-dominating defs.
    const size_t call_argc = inst.operands.size() > 0 ? (inst.operands.size() - 1) : 0;
    std::vector<nir_def *> eval_args(call_argc, nullptr);
    std::vector<AggValue> eval_agg_args(call_argc);
    for (size_t k = 0; k < call_argc; ++k) {
        const uint32_t op_vid = inst.operands[1 + k];
        const AirValue *ov = get_value(mod, &fn, op_vid);
        if (ov && is_aggregate_type(mod, ov->type_id)) {
            eval_agg_args[k] = get_agg_val(op_vid);
        } else {
            eval_args[k] = get_val(op_vid);
        }
    }

    nir_def *fp_id = coerce_bits(&b, get_val(inst.operands[0]), 32, false);
    std::vector<nir_if *> ifs;
    ifs.reserve(cands.size());
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        nir_def *cond = nir_ieq_imm(&b, fp_id, static_cast<int32_t>(cands[ci].id));
        if (cands[ci].alt_id != 0u) {
            cond = nir_ior(&b, cond, nir_ieq_imm(&b, fp_id, static_cast<int32_t>(cands[ci].alt_id)));
        }
        ifs.push_back(nir_push_if(&b, cond));
        inline_resolved_callee(inst,
                               *cands[ci].cmod,
                               *cands[ci].cfn,
                               cands[ci].copts,
                               ret_var,
                               ret_agg_vars.empty() ? nullptr : &ret_agg_vars,
                               &eval_args,
                               &eval_agg_args);
        if (ci + 1 < cands.size()) {
            nir_push_else(&b, ifs.back());
        }
    }
    for (auto it = ifs.rbegin(); it != ifs.rend(); ++it) {
        nir_pop_if(&b, *it);
    }

    if (has_ret) {
        if (!ret_agg_vars.empty()) {
            AggValue av;
            for (nir_variable *v : ret_agg_vars) {
                av.fields.push_back(nir_load_var(&b, v));
            }
            bind_agg(inst.result_val, av);
        } else if (ret_var) {
            bind_val(inst.result_val, nir_load_var(&b, ret_var));
        }
    }
    return true;
}

bool AirToNirConverter::try_inline_module_call(const AirInst &inst, const std::string &cname) {
    if (cname.empty() || inline_depth >= 16u) {
        return false;
    }
    const std::string base_name = strip_visible_fn_suffix(cname);
    const AirModule *callee_mod = &mod;
    const NVAirCompileOptions *callee_opts = opts;
    const AirFunction *callee = nullptr;

    for (const auto &f : mod.functions) {
        if (!f.is_declaration && !f.blocks.empty() && (f.name == cname || f.name == base_name) && &f != &fn) {
            callee = &f;
            break;
        }
    }
    if (!callee && linked_units) {
        for (const auto &unit : *linked_units) {
            if (!unit.name.empty() && (unit.name == base_name || unit.name == cname)) {
                for (const auto &f : unit.mod.functions) {
                    if (!f.is_declaration &&
                        !f.blocks.empty() &&
                        (f.name == unit.name || f.name == base_name || f.name == cname)) {
                        callee = &f;
                        callee_mod = &unit.mod;
                        callee_opts = &unit.opts;
                        break;
                    }
                }
                if (callee) {
                    break;
                }
            }
        }
        if (!callee) {
            for (const auto &unit : *linked_units) {
                for (const auto &f : unit.mod.functions) {
                    if (!f.is_declaration && !f.blocks.empty() && (f.name == base_name || f.name == cname)) {
                        callee = &f;
                        callee_mod = &unit.mod;
                        callee_opts = &unit.opts;
                        break;
                    }
                }
                if (callee) {
                    break;
                }
            }
        }
    }
    if (!callee) {
        return false;
    }

    inline_resolved_callee(inst, *callee_mod, *callee, callee_opts, nullptr, nullptr);
    return true;
}

void AirToNirConverter::lower_simdgroup_matrix_call(const AirInst &inst, const std::string &cname) {
    auto arg = [&](size_t idx) -> nir_def * {
        return (1 + idx < inst.operands.size()) ? get_val(inst.operands[1 + idx]) : nir_imm_int(&b, 0);
    };
    auto shfl_u32 = [&](nir_def *val32, nir_def *lane) -> nir_def * {
        return emit_shuffle(&b, nir_intrinsic_shuffle, val32, lane);
    };
    auto shfl_vec2 = [&](nir_def *v2, nir_def *lane) -> nir_def * {
        if (v2->bit_size == 16) {
            nir_def *p = nir_pack_32_2x16(&b, v2);
            return nir_unpack_32_2x16(&b, shfl_u32(p, lane));
        }
        nir_def *c0 = shfl_u32(nir_channel(&b, v2, 0), lane);
        nir_def *c1 = shfl_u32(nir_channel(&b, v2, 1), lane);
        return nir_vec2(&b, c0, c1);
    };

    if (cname.find("air.simdgroup_matrix_8x8_init_filled") == 0) {
        const unsigned bits = scalar_bit_size(mod, inst.type_id);
        nir_def *s = arg(0);
        if (s->num_components > 1) {
            s = nir_channel(&b, s, 0);
        }
        if (s->bit_size != bits) {
            s = is_float_type(mod, inst.type_id) ? nir_f2fN(&b, s, bits) : coerce_bits(&b, s, bits, false);
        }
        bind_val(inst.result_val, nir_vec2(&b, s, s));
        return;
    }

    if (cname.find("air.simdgroup_matrix_8x8_init_diag") == 0) {
        const unsigned bits = scalar_bit_size(mod, inst.type_id);
        nir_def *s = arg(0);
        if (s->num_components > 1) {
            s = nir_channel(&b, s, 0);
        }
        if (s->bit_size != bits) {
            s = is_float_type(mod, inst.type_id) ? nir_f2fN(&b, s, bits) : coerce_bits(&b, s, bits, false);
        }
        nir_def *z = nir_imm_intN_t(&b, 0, bits);
        nir_def *lane = nir_load_subgroup_invocation(&b);
        nir_def *row = nir_ushr_imm(&b, lane, 2);
        nir_def *col0 = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 3), 1);
        nir_def *col1 = nir_iadd_imm(&b, col0, 1);
        nir_def *e0 = nir_bcsel(&b, nir_ieq(&b, row, col0), s, z);
        nir_def *e1 = nir_bcsel(&b, nir_ieq(&b, row, col1), s, z);
        bind_val(inst.result_val, nir_vec2(&b, e0, e1));
        return;
    }

    auto try_get_const_u64 = [](nir_def *d, unsigned comp, uint64_t &out) -> bool {
        for (int depth = 0; depth < 8 && d; ++depth) {
            nir_instr *ins = nir_def_instr(d);
            if (ins->type == nir_instr_type_load_const) {
                nir_load_const_instr *lc = nir_instr_as_load_const(ins);
                if (comp >= d->num_components) {
                    return false;
                }
                out = nir_const_value_as_uint(lc->value[comp], d->bit_size);
                return true;
            }
            if (ins->type != nir_instr_type_alu) {
                return false;
            }
            nir_alu_instr *alu = nir_instr_as_alu(ins);
            if (alu->op == nir_op_mov ||
                alu->op == nir_op_u2u32 ||
                alu->op == nir_op_u2u64 ||
                alu->op == nir_op_i2i32 ||
                alu->op == nir_op_i2i64) {
                comp = alu->src[0].swizzle[comp];
                d = alu->src[0].src.ssa;
            } else if ((alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) &&
                       comp < nir_op_infos[alu->op].num_inputs) {
                unsigned next_comp = alu->src[comp].swizzle[0];
                d = alu->src[comp].src.ssa;
                comp = next_comp;
            } else {
                return false;
            }
        }
        return false;
    };

    std::function<bool(nir_def *, unsigned, uint64_t, int)> is_provably_mult_of;
    is_provably_mult_of = [&](nir_def *d, unsigned comp, uint64_t m, int depth) -> bool {
        if (!d || m <= 1ULL || depth > 8) {
            return m <= 1ULL;
        }
        uint64_t cval = 0;
        if (try_get_const_u64(d, comp, cval)) {
            return (cval % m) == 0ULL;
        }
        nir_instr *ins = nir_def_instr(d);
        if (ins->type != nir_instr_type_alu) {
            return false;
        }
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        if (alu->op == nir_op_mov ||
            alu->op == nir_op_u2u32 ||
            alu->op == nir_op_u2u64 ||
            alu->op == nir_op_i2i32 ||
            alu->op == nir_op_i2i64) {
            return is_provably_mult_of(alu->src[0].src.ssa, alu->src[0].swizzle[comp], m, depth + 1);
        }
        if ((alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) &&
            comp < nir_op_infos[alu->op].num_inputs) {
            return is_provably_mult_of(alu->src[comp].src.ssa, alu->src[comp].swizzle[0], m, depth + 1);
        }
        if (alu->op == nir_op_ishl) {
            uint64_t sh = 0;
            if (try_get_const_u64(alu->src[1].src.ssa, alu->src[1].swizzle[comp], sh) &&
                sh < 63ULL &&
                ((1ULL << sh) % m) == 0ULL) {
                return true;
            }
        } else if (alu->op == nir_op_imul) {
            return is_provably_mult_of(alu->src[0].src.ssa, alu->src[0].swizzle[comp], m, depth + 1) ||
                   is_provably_mult_of(alu->src[1].src.ssa, alu->src[1].swizzle[comp], m, depth + 1);
        } else if (alu->op == nir_op_iadd || alu->op == nir_op_isub) {
            return is_provably_mult_of(alu->src[0].src.ssa, alu->src[0].swizzle[comp], m, depth + 1) &&
                   is_provably_mult_of(alu->src[1].src.ssa, alu->src[1].swizzle[comp], m, depth + 1);
        } else if (alu->op == nir_op_iand && (m & (m - 1ULL)) == 0ULL) {
            uint64_t mask = 0;
            if ((try_get_const_u64(alu->src[1].src.ssa, alu->src[1].swizzle[comp], mask) ||
                 try_get_const_u64(alu->src[0].src.ssa, alu->src[0].swizzle[comp], mask)) &&
                (mask & (m - 1ULL)) == 0ULL) {
                return true;
            }
        }
        return false;
    };

    const bool matrix_load = cname.find("air.simdgroup_matrix_8x8_load") == 0;
    const bool matrix_store = cname.find("air.simdgroup_matrix_8x8_store") == 0;
    nir_def *strides = nullptr;
    nir_def *origin = nullptr;
    if (matrix_load || matrix_store) {
        const size_t first = matrix_load ? 1u : 2u;
        if (inst.operands.size() != first + 4u) {
            err = "invalid simdgroup matrix memory operands";
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            return;
        }
        for (size_t i = first + 1u; i < inst.operands.size(); ++i) {
            const AirValue *value = get_value(mod, &fn, inst.operands[i]);
            uint32_t type = value ? value->type_id : kInvalidId;
            if (type < mod.types.size() && mod.types[type].kind == TypeKind::Vector) {
                type = mod.types[type].elem_type;
            }
            if (type >= mod.types.size() || mod.types[type].kind != TypeKind::Integer) {
                err = "expected integer simdgroup matrix layout";
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                return;
            }
        }
        const unsigned pbits = is_32bit_addrspace(get_ptr_space(inst.operands[first])) ? 32u : 64u;
        nir_def *shape_or_pitch = arg(first);
        nir_def *strides_or_origin = arg(first + 1u);
        nir_def *origin_or_transpose = arg(first + 2u);
        if (shape_or_pitch->num_components == 2u &&
            strides_or_origin->num_components == 2u &&
            origin_or_transpose->num_components == 2u) {
            // The source extent can include pitch padding beyond the 8x8 tile.
            for (unsigned i = 0; i < 2; ++i) {
                uint64_t extent = 0;
                if (try_get_const_u64(shape_or_pitch, i, extent) && extent < 8u) {
                    err = "simdgroup matrix extent smaller than tile";
                    fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                    return;
                }
            }
            strides = coerce_bits(&b, strides_or_origin, pbits, false);
            origin = coerce_bits(&b, origin_or_transpose, pbits, false);
        } else if (shape_or_pitch->num_components == 1u &&
                   strides_or_origin->num_components == 2u &&
                   origin_or_transpose->num_components == 1u) {
            // Older AIR supplies a row stride, an untransposed origin and a transpose flag.
            nir_def *pitch = coerce_bits(&b, shape_or_pitch, pbits, false);
            nir_def *one = nir_imm_intN_t(&b, 1, pbits);
            strides = nir_vec2(&b, one, pitch);
            origin = coerce_bits(&b, strides_or_origin, pbits, false);
            uint64_t transpose = 0;
            const bool fixed = try_get_const_u64(origin_or_transpose, 0, transpose);
            if (!fixed || transpose) {
                nir_def *swapped = nir_vec2(&b, nir_channel(&b, origin, 1), nir_channel(&b, origin, 0));
                nir_def *column_major = nir_vec2(&b, pitch, one);
                nir_def *cond =
                    origin_or_transpose->bit_size == 1u ? origin_or_transpose : nir_ine_imm(&b, origin_or_transpose, 0);
                strides = fixed ? column_major : nir_bcsel(&b, cond, column_major, strides);
                origin = fixed ? swapped : nir_bcsel(&b, cond, swapped, origin);
            }
        } else {
            err = "unsupported simdgroup matrix memory layout";
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            return;
        }
    }

    if (matrix_load) {
        const uint32_t ptr_vid = inst.operands[1];
        const uint32_t aspace = get_ptr_space(ptr_vid);
        const unsigned bits = scalar_bit_size(mod, inst.type_id);
        const uint64_t elem_bytes = std::max<uint64_t>(1, bits / 8);
        const unsigned pbits = is_32bit_addrspace(aspace) ? 32u : 64u;
        nir_def *base_ptr = coerce_bits(&b, get_val(ptr_vid), pbits, false);

        nir_def *lane = nir_load_subgroup_invocation(&b);
        nir_def *sx = nir_channel(&b, strides, 0);
        nir_def *sy = nir_channel(&b, strides, 1);
        nir_def *ox = nir_channel(&b, origin, 0);
        nir_def *oy = nir_channel(&b, origin, 1);

        uint64_t sx_const = 0, sy_const = 0;
        const bool sx_is_1 = try_get_const_u64(strides, 0, sx_const) && sx_const == 1ULL;
        const bool sy_is_1 = try_get_const_u64(strides, 1, sy_const) && sy_const == 1ULL;
        const uint32_t base_align = get_known_ptr_align(ptr_vid);

        auto bind_tile = [&](nir_def *tile) {
            uint64_t pitch = 0;
            if (aspace == kAddrSpaceThreadgroup &&
                sx_is_1 &&
                (bits == 32u || is_bfloat_type(inst.type_id)) &&
                try_get_const_u64(strides, 1, pitch) &&
                pitch >= 8 &&
                pitch <= UINT32_MAX / elem_bytes &&
                !(pitch & 1)) {
                nir_builder at = nir_builder_at(nir_before_instr(nir_def_instr(tile)));
                auto *offset = nir_iadd(&at, ox, nir_imul(&at, oy, sy));
                auto *base = nir_iadd(&at, base_ptr, nir_imul_imm(&at, offset, elem_bytes));
                shared_matrix_tiles.emplace(tile, SharedMatrixTile {base, static_cast<uint32_t>(pitch * elem_bytes)});
            }
            bind_val(inst.result_val, tile);
        };

        // Hardware LDSM.16.M88/MT88 for 16B-aligned FP16 threadgroup 8x8 tiles on TC-capable GPUs.
        if (aspace == kAddrSpaceThreadgroup &&
            bits == 16u &&
            !(opts && opts->disable_tensor_cores) &&
            base_align >= 16u) {
            const bool ldsm_row =
                sx_is_1 && is_provably_mult_of(strides, 1, 8ULL, 0) && is_provably_mult_of(origin, 0, 8ULL, 0);
            const bool ldsm_col =
                sy_is_1 && is_provably_mult_of(strides, 0, 8ULL, 0) && is_provably_mult_of(origin, 1, 8ULL, 0);
            if (ldsm_row || ldsm_col) {
                // Mask lane to 0..7 so inactive lanes 8..31 still hold valid in-bounds SMEM addresses.
                nir_def *lane8 = nir_iand_imm(&b, lane, 7u);
                nir_def *elem_idx = ldsm_row ? nir_iadd(&b, ox, nir_imul(&b, nir_iadd(&b, oy, lane8), sy))
                                             : nir_iadd(&b, oy, nir_imul(&b, nir_iadd(&b, ox, lane8), sx));
                nir_def *ldsm_addr = nir_iadd(&b, base_ptr, nir_ishl_imm(&b, elem_idx, 1));
                nir_intrinsic_instr *ldsm = nir_intrinsic_instr_create(nir, nir_intrinsic_cmat_load_shared_nv);
                ldsm->num_components = 2;
                ldsm->src[0] = nir_src_for_ssa(ldsm_addr);
                ldsm->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
                nir_intrinsic_set_num_matrices(ldsm, 1);
                nir_intrinsic_set_matrix_layout(
                    ldsm, ldsm_row ? GLSL_MATRIX_LAYOUT_ROW_MAJOR : GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
                nir_intrinsic_set_base(ldsm, 0);
                nir_def_init(&ldsm->instr, &ldsm->def, 2, 16);
                nir_builder_instr_insert(&b, &ldsm->instr);
                bind_tile(&ldsm->def);
                return;
            }
        }

        nir_def *row = coerce_bits(&b, nir_ushr_imm(&b, lane, 2), pbits, false);
        nir_def *col0 = coerce_bits(&b, nir_ishl_imm(&b, nir_iand_imm(&b, lane, 3), 1), pbits, false);
        nir_def *row_term = nir_imul(&b, nir_iadd(&b, oy, row), sy);
        nir_def *idx0 = sx_is_1 ? nir_iadd(&b, nir_iadd(&b, ox, col0), row_term)
                                : nir_iadd(&b, nir_imul(&b, nir_iadd(&b, ox, col0), sx), row_term);
        nir_def *addr0 = nir_iadd(&b, base_ptr, nir_imul_imm(&b, idx0, elem_bytes));

        const bool is_ro = (aspace == kAddrSpaceConstant) || (readonly_ptrs.count(ptr_vid) > 0);
        const uint32_t vec_align = static_cast<uint32_t>(elem_bytes * 2ULL);
        const bool can_vec2 = sx_is_1 &&
                              (bits == 16u || bits == 32u) &&
                              base_align >= vec_align &&
                              is_provably_mult_of(origin, 0, 2ULL, 0) &&
                              is_provably_mult_of(strides, 1, 2ULL, 0);
        auto load_n = [&](unsigned comps, nir_def *a, uint32_t al) -> nir_def * {
            if (aspace == kAddrSpaceObjectPayload) {
                return emit_load_task_payload(&b, comps, bits, a, al);
            }
            if (aspace == kAddrSpaceThreadgroup) {
                return emit_load_shared(&b, comps, bits, a, al);
            }
            if (aspace == kAddrSpacePrivate) {
                return emit_load_scratch(&b, comps, bits, a, al);
            }
            return emit_load_global(&b, comps, bits, a, al, is_ro);
        };
        if (can_vec2) {
            bind_tile(load_n(2, addr0, vec_align));
            return;
        }
        nir_def *col1 = nir_iadd_imm(&b, col0, 1);
        nir_def *idx1 = sx_is_1 ? nir_iadd(&b, nir_iadd(&b, ox, col1), row_term)
                                : nir_iadd(&b, nir_imul(&b, nir_iadd(&b, ox, col1), sx), row_term);
        nir_def *addr1 = nir_iadd(&b, base_ptr, nir_imul_imm(&b, idx1, elem_bytes));
        const uint32_t sc_align = static_cast<uint32_t>(elem_bytes);
        bind_val(inst.result_val, nir_vec2(&b, load_n(1, addr0, sc_align), load_n(1, addr1, sc_align)));
        return;
    }

    if (matrix_store) {
        nir_def *mat = resize_vec(&b, arg(0), 2);
        const uint32_t ptr_vid = inst.operands[2];
        const uint32_t aspace = get_ptr_space(ptr_vid);
        const unsigned bits = mat->bit_size;
        const uint64_t elem_bytes = std::max<uint64_t>(1, bits / 8);
        const unsigned pbits = is_32bit_addrspace(aspace) ? 32u : 64u;
        nir_def *base_ptr = coerce_bits(&b, get_val(ptr_vid), pbits, false);

        nir_def *lane = nir_load_subgroup_invocation(&b);
        nir_def *row = coerce_bits(&b, nir_ushr_imm(&b, lane, 2), pbits, false);
        nir_def *col0 = coerce_bits(&b, nir_ishl_imm(&b, nir_iand_imm(&b, lane, 3), 1), pbits, false);

        nir_def *sx = nir_channel(&b, strides, 0);
        nir_def *sy = nir_channel(&b, strides, 1);
        nir_def *ox = nir_channel(&b, origin, 0);
        nir_def *oy = nir_channel(&b, origin, 1);

        uint64_t sx_const = 0;
        const bool sx_is_1 = try_get_const_u64(strides, 0, sx_const) && sx_const == 1ULL;
        nir_def *row_term = nir_imul(&b, nir_iadd(&b, oy, row), sy);
        nir_def *idx0 = sx_is_1 ? nir_iadd(&b, nir_iadd(&b, ox, col0), row_term)
                                : nir_iadd(&b, nir_imul(&b, nir_iadd(&b, ox, col0), sx), row_term);
        nir_def *addr0 = nir_iadd(&b, base_ptr, nir_imul_imm(&b, idx0, elem_bytes));

        auto store_n = [&](nir_def *v, nir_def *a, uint32_t al) {
            if (aspace == kAddrSpaceObjectPayload) {
                emit_store_task_payload(&b, v, a, al);
            } else if (aspace == kAddrSpaceThreadgroup) {
                emit_store_shared(&b, v, a, al);
            } else if (aspace == kAddrSpacePrivate) {
                emit_store_scratch(&b, v, a, al);
            } else {
                emit_store_global(&b, v, a, al);
            }
        };
        const uint32_t vec_align = static_cast<uint32_t>(elem_bytes * 2ULL);
        const bool can_vec2 = sx_is_1 &&
                              (bits == 16u || bits == 32u) &&
                              get_known_ptr_align(ptr_vid) >= vec_align &&
                              is_provably_mult_of(origin, 0, 2ULL, 0) &&
                              is_provably_mult_of(strides, 1, 2ULL, 0);
        if (can_vec2) {
            store_n(mat, addr0, vec_align);
            return;
        }
        nir_def *col1 = nir_iadd_imm(&b, col0, 1);
        nir_def *idx1 = sx_is_1 ? nir_iadd(&b, nir_iadd(&b, ox, col1), row_term)
                                : nir_iadd(&b, nir_imul(&b, nir_iadd(&b, ox, col1), sx), row_term);
        nir_def *addr1 = nir_iadd(&b, base_ptr, nir_imul_imm(&b, idx1, elem_bytes));
        const uint32_t sc_align = static_cast<uint32_t>(elem_bytes);
        store_n(nir_channel(&b, mat, 0), addr0, sc_align);
        store_n(nir_channel(&b, mat, 1), addr1, sc_align);
        return;
    }

    if (cname.find("air.simdgroup_matrix_8x8_multiply") == 0 && inst.operands.size() >= 3) {
        const bool is_mac = cname.find("multiply_accumulate") != std::string::npos && inst.operands.size() >= 4;
        const AirValue *va = get_value(mod, &fn, inst.operands[1]);
        const AirValue *vb = get_value(mod, &fn, inst.operands[2]);
        const bool a_is_bf16 = va && is_bfloat_type(va->type_id);
        const bool b_is_bf16 = vb && is_bfloat_type(vb->type_id);
        const bool dst_is_bf16 = is_bfloat_type(inst.type_id);

        nir_def *mat_a = resize_vec(&b, arg(0), 2);
        nir_def *mat_b = resize_vec(&b, arg(1), 2);
        const unsigned dst_bits = scalar_bit_size(mod, inst.type_id);
        nir_def *mat_c = is_mac ? resize_vec(&b, arg(2), 2) : nir_imm_zero(&b, 2, dst_bits);
        if (!dst_is_bf16 && mat_c->bit_size != dst_bits) {
            mat_c = nir_f2fN(&b, mat_c, dst_bits);
        }

        const bool use_hmma = !(opts && opts->disable_tensor_cores) &&
                              !a_is_bf16 &&
                              !b_is_bf16 &&
                              !dst_is_bf16 &&
                              mat_a->bit_size == 16 &&
                              mat_b->bit_size == 16 &&
                              (dst_bits == 16 || dst_bits == 32);
        if (use_hmma) {
            // Hardware MOVM.16.MT88 transposes 8x8 FP16 B into HMMA column-major B operand.
            nir_def *hmma_b = nir_cmat_mov_transpose_nv(&b, mat_b);

            nir_def *z16 = nir_imm_float16(&b, 0.0f);
            nir_def *hmma_a = nir_vec4(&b, nir_channel(&b, mat_a, 0), nir_channel(&b, mat_a, 1), z16, z16);
            nir_def *zd = nir_imm_floatN_t(&b, 0.0, dst_bits);
            nir_def *hmma_c = nir_vec4(&b, nir_channel(&b, mat_c, 0), nir_channel(&b, mat_c, 1), zd, zd);

            // Bitfield layout matches struct nak_nir_cmat_mul_add_flags (M16N8K8_FLOAT = 3).
            const uint32_t cmat_flags = 3u |
                                        ((static_cast<uint32_t>(GLSL_TYPE_FLOAT16) & 0x1Fu) << 3) |
                                        ((static_cast<uint32_t>(GLSL_TYPE_FLOAT16) & 0x1Fu) << 8);
            nir_intrinsic_instr *mma = nir_intrinsic_instr_create(nir, nir_intrinsic_cmat_muladd_nv);
            mma->num_components = 4;
            mma->src[0] = nir_src_for_ssa(hmma_a);
            mma->src[1] = nir_src_for_ssa(hmma_b);
            mma->src[2] = nir_src_for_ssa(hmma_c);
            nir_intrinsic_set_flags(mma, cmat_flags);
            nir_def_init(&mma->instr, &mma->def, 4, dst_bits);
            nir_builder_instr_insert(&b, &mma->instr);

            bind_val(inst.result_val, nir_vec2(&b, nir_channel(&b, &mma->def, 0), nir_channel(&b, &mma->def, 1)));
            return;
        }

        // Software warp-shuffle 8x8x8 outer-product fallback (FP32, BF16, or non-Tensor-Core SKUs).
        const unsigned acc_bits = (a_is_bf16 || b_is_bf16 || dst_is_bf16) ? 32u : dst_bits;
        auto shared_pair = [&](nir_def *tile, unsigned index, bool left) -> nir_def * {
            auto it = shared_matrix_tiles.find(tile);
            if (it == shared_matrix_tiles.end() || nir_def_instr(tile)->block != nir_cursor_current_block(b.cursor))
                return nullptr;
            auto &src = it->second;
            auto &value = left ? src.left[index] : src.right[index];
            if (value)
                return value;

            // Take the snapshot at the load. The application may reuse the tile before the multiply.
            nir_builder read = nir_builder_at(nir_after_instr(nir_def_instr(tile)));
            auto *lane = nir_load_subgroup_invocation(&read);
            auto *pair = left ? nir_imm_int(&read, index) : nir_iand_imm(&read, lane, 3);
            auto *row = left ? nir_ushr_imm(&read, lane, 2) : nir_imm_int(&read, index);
            // LDSM takes one address per row. Ordinary vector loads take one per pair.
            const bool matrix = nir_def_as_intrinsic(tile)->intrinsic == nir_intrinsic_cmat_load_shared_nv;
            auto *owner = matrix ? row : nir_iadd(&read, nir_ishl_imm(&read, row, 2), pair);
            auto *base = emit_shuffle(&read, nir_intrinsic_shuffle, src.base, owner);
            auto *addr = nir_iadd(&read, base, nir_imul_imm(&read, row, src.row_bytes));
            const unsigned bytes = 2u * tile->bit_size / 8u;
            addr = nir_iadd(&read, addr, nir_imul_imm(&read, pair, bytes));
            value = emit_load_shared(&read, 2, tile->bit_size, addr, bytes);
            return value;
        };
        auto quad_bcast_vec2 = [&](nir_def *v2, unsigned quad_lane) -> nir_def * {
            nir_def *ql = nir_imm_int(&b, static_cast<int>(quad_lane));
            if (v2->bit_size == 16u) {
                nir_def *p = nir_pack_32_2x16(&b, v2);
                return nir_unpack_32_2x16(&b, emit_shuffle(&b, nir_intrinsic_quad_broadcast, p, ql));
            }
            nir_def *c0 = emit_shuffle(&b, nir_intrinsic_quad_broadcast, nir_channel(&b, v2, 0), ql);
            nir_def *c1 = emit_shuffle(&b, nir_intrinsic_quad_broadcast, nir_channel(&b, v2, 1), ql);
            return nir_vec2(&b, c0, c1);
        };
        nir_def *lane = nir_load_subgroup_invocation(&b);
        nir_def *t = nir_iand_imm(&b, lane, 3u);
        nir_def *acc =
            dst_is_bf16 ? bf16_to_f32(mat_c) : ((mat_c->bit_size != acc_bits) ? nir_f2fN(&b, mat_c, acc_bits) : mat_c);
        for (unsigned p = 0; p < 4u; ++p) {
            nir_def *a_pair = shared_pair(mat_a, p, true);
            if (!a_pair)
                a_pair = quad_bcast_vec2(mat_a, p);
            for (unsigned sub = 0; sub < 2u; ++sub) {
                const unsigned k = (p << 1) | sub;
                nir_def *a_k = nir_channel(&b, a_pair, sub);
                if (a_is_bf16) {
                    a_k = bf16_to_f32(a_k);
                } else if (a_k->bit_size != acc_bits) {
                    a_k = nir_f2fN(&b, a_k, acc_bits);
                }
                nir_def *b_pair = shared_pair(mat_b, k, false);
                if (!b_pair) {
                    auto *b_lane = k == 0u ? t : nir_iadd_imm(&b, t, static_cast<int>(k * 4u));
                    b_pair = shfl_vec2(mat_b, b_lane);
                }
                if (b_is_bf16) {
                    b_pair = bf16_to_f32(b_pair);
                } else if (b_pair->bit_size != acc_bits) {
                    b_pair = nir_f2fN(&b, b_pair, acc_bits);
                }
                acc = nir_ffma(&b, nir_vec2(&b, a_k, a_k), b_pair, acc);
            }
        }
        if (dst_is_bf16) {
            acc = f32_to_bf16(acc);
        }
        bind_val(inst.result_val, acc);
        return;
    }
}

void AirToNirConverter::lower_call(const AirInst &inst) {
    if (inst.operands.empty()) {
        return;
    }
    const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
    if (!cv || cv->kind != ValueKind::Function) {
        try_lower_indirect_call(inst);
        return;
    }
    const std::string cname = cv->name;
    if (try_inline_module_call(inst, cname)) {
        return;
    }
    auto arg = [&](size_t idx) -> nir_def * {
        return (1 + idx < inst.operands.size()) ? get_val(inst.operands[1 + idx]) : nir_imm_int(&b, 0);
    };

    if (cname.find("air.get_function_pointer_visible_function_table") == 0 && inst.operands.size() >= 3) {
        nir_def *tbl = coerce_bits(&b, arg(0), 64, false);
        nir_def *idx = coerce_bits(&b, arg(1), 64, false);
        nir_def *slot_addr = nir_iadd(&b, tbl, nir_ishl_imm(&b, idx, 3));
        nir_def *fid = emit_load_global(&b, 1, 32, slot_addr, 4, true);
        bind_val(inst.result_val, coerce_bits(&b, fid, scalar_bit_size(mod, inst.type_id), false));
        return;
    }

    // Null texture / sampler descriptor handles resolve to reserved slot 0.
    if (cname.find("air.get_null_texture_") == 0 || cname.find("air.get_null_sampler") == 0) {
        if (inst.result_val != kInvalidId) {
            bind_val(inst.result_val, make_zero_def(&b, mod, inst.type_id));
        }
        return;
    }
    if (cname.find("air.is_null_texture_") == 0 && inst.operands.size() >= 2) {
        nir_def *is_null = nir_ieq_imm(&b, coerce_bits(&b, arg(0), 32, false), 0);
        bind_val(inst.result_val, coerce_bits(&b, is_null, scalar_bit_size(mod, inst.type_id), false));
        return;
    }
    if (cname.find("air.fence_texture_") == 0) {
        emit_barrier(&b, SCOPE_NONE, SCOPE_DEVICE, nir_var_mem_global);
        return;
    }

    // Device-coherent global memory intrinsics.
    if (cname.find("air.load.device_coherent.") == 0 && inst.operands.size() >= 2) {
        const unsigned comps = value_num_components(mod, inst.type_id);
        const unsigned bits = scalar_bit_size(mod, inst.type_id);
        const uint32_t align =
            std::min<uint32_t>(std::max<uint32_t>(1u, bits / 8u), get_ptr_max_align(inst.operands[1]));
        nir_def *ptr = coerce_bits(&b, arg(0), 64, false);
        bind_val(inst.result_val, emit_load_global(&b, comps, bits, ptr, align, false, true));
        return;
    }
    if (cname.find("air.store.device_coherent.") == 0 && inst.operands.size() >= 3) {
        nir_def *val = arg(0);
        const uint32_t align =
            std::min<uint32_t>(std::max<uint32_t>(1u, val->bit_size / 8u), get_ptr_max_align(inst.operands[2]));
        nir_def *ptr = coerce_bits(&b, arg(1), 64, false);
        emit_store_global(&b, val, ptr, align, true);
        return;
    }

    AirTexCallInfo tex_call {};
    if (parse_air_texture_call(cname, tex_call)) {
        lower_texture_call(inst, cname, tex_call);
        return;
    }
    if (lower_graphics_call(inst, cname)) {
        return;
    }

    // Barriers: decode Metal mem_flags (operand 1) and thread_scope (operand 2) to avoid spurious L1/GPU flushes.
    if (cname.find("air.wg.barrier") == 0 ||
        cname.find("air.threadgroup_barrier") == 0 ||
        cname.find("air.simdgroup_barrier") == 0 ||
        cname.find("air.simdgroup.barrier") == 0) {
        const bool is_simd = (cname.find("air.simdgroup") == 0);
        // NAK only lowers SCOPE_NONE and SCOPE_WORKGROUP execution barriers.
        const mesa_scope exec_scope = is_simd ? SCOPE_NONE : SCOPE_WORKGROUP;
        mesa_scope mem_scope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
        unsigned modes = nir_var_mem_shared | nir_var_mem_global;
        if (inst.operands.size() >= 2) {
            const AirValue *fv = get_value(mod, &fn, inst.operands[1]);
            if (fv && (fv->kind == ValueKind::ConstInt || fv->kind == ValueKind::ConstNull)) {
                const uint64_t mf = (fv->kind == ValueKind::ConstInt) ? fv->int_val : 0ULL;
                modes = 0u;
                if (mf & 0x1ULL)
                    modes |= nir_var_mem_global;
                if (mf & 0x2ULL)
                    modes |= nir_var_mem_shared;
                if (mf & 0x4ULL)
                    modes |= nir_var_mem_global | nir_var_image;
                if (mf & 0x8ULL)
                    modes |= nir_var_mem_shared;
                if (mf & 0x10ULL)
                    modes |= nir_var_mem_task_payload;
            }
        }
        if (inst.operands.size() >= 3) {
            const AirValue *sv = get_value(mod, &fn, inst.operands[2]);
            if (sv && (sv->kind == ValueKind::ConstInt || sv->kind == ValueKind::ConstNull)) {
                const uint64_t sc = (sv->kind == ValueKind::ConstInt) ? sv->int_val : 0ULL;
                if (sc == 0ULL)
                    mem_scope = SCOPE_INVOCATION;
                else if (sc == 1ULL)
                    mem_scope = SCOPE_WORKGROUP;
                else if (sc == 2ULL)
                    mem_scope = SCOPE_DEVICE;
                else if (sc == 4ULL)
                    mem_scope = SCOPE_SUBGROUP;
            }
        }
        if (modes != 0u) {
            const mesa_scope min_scope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
            if (mem_scope < min_scope) {
                mem_scope = min_scope;
            }
        }
        if (exec_scope != SCOPE_NONE || modes != 0u) {
            emit_barrier(&b, exec_scope, mem_scope, static_cast<nir_variable_mode>(modes));
        }
        return;
    }
    if (cname.find("air.get_simdgroup_size") == 0) {
        bind_val(inst.result_val, nir_imm_intN_t(&b, 32, scalar_bit_size(mod, inst.type_id)));
        return;
    }
    if (cname.find("air.simdgroup_matrix_8x8_") == 0) {
        lower_simdgroup_matrix_call(inst, cname);
        return;
    }

    if ((cname.find("_compute_command") != std::string::npos || cname.find("_render_command") != std::string::npos) &&
        cname.find("air.") == 0 &&
        inst.operands.size() >= 3) {
        nir_def *icb_va = coerce_bits(&b, arg(0), 64, false);
        nir_def *cmd_idx = coerce_bits(&b, arg(1), 32, false);
        nir_def *slot_off =
            nir_iadd_imm(&b, nir_ishl_imm(&b, nir_u2u64(&b, cmd_idx), NV_ICB_SLOT_SHIFT), NV_ICB_HEADER_BYTES);
        nir_def *slot_va = nir_iadd(&b, icb_va, slot_off);
        auto st32 = [&](nir_def *v, uint32_t off) { emit_store_global(&b, v, nir_iadd_imm(&b, slot_va, off), 4); };
        auto st64 = [&](nir_def *v, uint32_t off) { emit_store_global(&b, v, nir_iadd_imm(&b, slot_va, off), 8); };
        auto ld32 = [&](uint32_t off) -> nir_def * {
            return emit_load_global(&b, 1, 32, nir_iadd_imm(&b, slot_va, off), 4, false);
        };

        if (cname == "air.reset_compute_command" || cname == "air.reset_render_command") {
            nir_def *z32 = nir_imm_int(&b, 0);
            st32(z32, NV_ICB_OFF_CMD_TYPE);
            st32(z32, NV_ICB_OFF_FLAGS);
            st64(nir_imm_int64(&b, 0), NV_ICB_OFF_PIPELINE_ID);
            st32(z32, NV_ICB_OFF_BUF_MASK_A);
            st32(z32, NV_ICB_OFF_BUF_MASK_B);
            st32(z32, NV_ICB_OFF_TG_MEM_MASK);
            return;
        }
        if ((cname == "air.set_pipeline_state_compute_command" || cname == "air.set_pipeline_state_render_command") &&
            inst.operands.size() >= 4) {
            st64(coerce_bits(&b, arg(2), 64, false), NV_ICB_OFF_PIPELINE_ID);
            st32(nir_ior_imm(&b, ld32(NV_ICB_OFF_FLAGS), NV_ICB_FLAG_HAS_PIPELINE), NV_ICB_OFF_FLAGS);
            return;
        }
        if ((cname.find("air.set_kernel_buffer_compute_command") == 0 ||
             cname.find("air.set_vertex_buffer_render_command") == 0) &&
            inst.operands.size() >= 6) {
            nir_def *buf_va = coerce_bits(&b, arg(2), 64, false);
            nir_def *stride64 = coerce_bits(&b, arg(3), 64, true);
            nir_def *bidx = coerce_bits(&b, arg(4), 32, false);
            nir_push_if(&b, nir_ult_imm(&b, bidx, NV_ROOT_CBUF_MAX_BUFFERS));
            nir_def *elem_off = nir_ishl_imm(&b, nir_u2u64(&b, bidx), 3);
            emit_store_global(&b, buf_va, nir_iadd(&b, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_BUFS_A), elem_off), 8);
            nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), bidx);
            st32(nir_ior(&b, ld32(NV_ICB_OFF_BUF_MASK_A), bit), NV_ICB_OFF_BUF_MASK_A);
            nir_def *stride32 =
                nir_bcsel(&b, nir_ige_imm(&b, stride64, 0), nir_u2u32(&b, stride64), nir_imm_int(&b, 0));
            nir_def *soff = nir_ishl_imm(&b, nir_u2u64(&b, bidx), 2);
            emit_store_global(&b, stride32, nir_iadd(&b, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_VTX_STRIDES), soff), 4);
            nir_pop_if(&b, nullptr);
            return;
        }
        if (cname.find("air.set_fragment_buffer_render_command") == 0 && inst.operands.size() >= 5) {
            nir_def *buf_va = coerce_bits(&b, arg(2), 64, false);
            nir_def *bidx = coerce_bits(&b, arg(3), 32, false);
            nir_push_if(&b, nir_ult_imm(&b, bidx, NV_ROOT_CBUF_MAX_BUFFERS));
            nir_def *elem_off = nir_ishl_imm(&b, nir_u2u64(&b, bidx), 3);
            emit_store_global(&b, buf_va, nir_iadd(&b, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_BUFS_B), elem_off), 8);
            nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), bidx);
            st32(nir_ior(&b, ld32(NV_ICB_OFF_BUF_MASK_B), bit), NV_ICB_OFF_BUF_MASK_B);
            nir_pop_if(&b, nullptr);
            return;
        }
        if (cname == "air.set_threadgroup_memory_length_compute_command" && inst.operands.size() >= 5) {
            nir_def *len = coerce_bits(&b, arg(2), 32, false);
            nir_def *tidx = coerce_bits(&b, arg(3), 32, false);
            nir_push_if(&b, nir_ult_imm(&b, tidx, NV_ROOT_CBUF_MAX_TG_BUFFERS));
            nir_def *toff = nir_ishl_imm(&b, nir_u2u64(&b, tidx), 2);
            emit_store_global(&b, len, nir_iadd(&b, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_TG_MEM_LENS), toff), 4);
            nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), tidx);
            st32(nir_ior(&b, ld32(NV_ICB_OFF_TG_MEM_MASK), bit), NV_ICB_OFF_TG_MEM_MASK);
            nir_pop_if(&b, nullptr);
            return;
        }
        if (cname == "air.set_stage_in_region_compute_command" && inst.operands.size() >= 5) {
            nir_def *orig = resize_vec(&b, coerce_bits(&b, arg(2), 32, false), 3);
            nir_def *sz = resize_vec(&b, coerce_bits(&b, arg(3), 32, false), 3);
            st32(nir_channel(&b, orig, 0), NV_ICB_OFF_P6);
            st32(nir_channel(&b, orig, 1), NV_ICB_OFF_P7);
            st32(nir_channel(&b, orig, 2), NV_ICB_OFF_P8);
            st32(nir_channel(&b, sz, 0), NV_ICB_OFF_P9);
            st32(nir_channel(&b, sz, 1), NV_ICB_OFF_P10);
            st32(nir_channel(&b, sz, 2), NV_ICB_OFF_P11);
            st32(nir_ior_imm(&b, ld32(NV_ICB_OFF_FLAGS), NV_ICB_FLAG_HAS_STAGE_IN), NV_ICB_OFF_FLAGS);
            return;
        }
        if (cname == "air.set_barrier_compute_command" || cname == "air.set_barrier_render_command") {
            st32(nir_ior_imm(&b, ld32(NV_ICB_OFF_FLAGS), NV_ICB_FLAG_BARRIER), NV_ICB_OFF_FLAGS);
            return;
        }
        if (cname == "air.clear_barrier_compute_command" || cname == "air.clear_barrier_render_command") {
            st32(nir_iand_imm(&b, ld32(NV_ICB_OFF_FLAGS), ~NV_ICB_FLAG_BARRIER), NV_ICB_OFF_FLAGS);
            return;
        }
        if ((cname == "air.concurrent_dispatch_threadgroups_compute_command" ||
             cname == "air.concurrent_dispatch_threads_compute_command") &&
            inst.operands.size() >= 5) {
            nir_def *grid = resize_vec(&b, coerce_bits(&b, arg(2), 32, false), 3);
            nir_def *tg = resize_vec(&b, coerce_bits(&b, arg(3), 32, false), 3);
            st32(nir_channel(&b, grid, 0), NV_ICB_OFF_P0);
            st32(nir_channel(&b, grid, 1), NV_ICB_OFF_P1);
            st32(nir_channel(&b, grid, 2), NV_ICB_OFF_P2);
            st32(nir_channel(&b, tg, 0), NV_ICB_OFF_P3);
            st32(nir_channel(&b, tg, 1), NV_ICB_OFF_P4);
            st32(nir_channel(&b, tg, 2), NV_ICB_OFF_P5);
            const uint32_t kind = (cname == "air.concurrent_dispatch_threads_compute_command")
                                      ? NV_ICB_CMD_DISPATCH_THREADS
                                      : NV_ICB_CMD_DISPATCH_GROUPS;
            st32(nir_imm_int(&b, kind), NV_ICB_OFF_CMD_TYPE);
            return;
        }
        if (cname == "air.draw_primitives_render_command" && inst.operands.size() >= 8) {
            st32(coerce_bits(&b, arg(2), 32, false), NV_ICB_OFF_P0);
            st32(nir_imm_int(&b, 0), NV_ICB_OFF_P1);
            st32(coerce_bits(&b, arg(3), 32, false), NV_ICB_OFF_P2);
            st32(coerce_bits(&b, arg(4), 32, false), NV_ICB_OFF_P3);
            st32(coerce_bits(&b, arg(5), 32, false), NV_ICB_OFF_P4);
            st32(nir_imm_int(&b, 0), NV_ICB_OFF_P5);
            st32(coerce_bits(&b, arg(6), 32, false), NV_ICB_OFF_P6);
            st32(nir_imm_int(&b, NV_ICB_CMD_DRAW), NV_ICB_OFF_CMD_TYPE);
            return;
        }
        if (cname.find("air.draw_indexed_primitives_render_command") == 0 && inst.operands.size() >= 9) {
            const bool is16 = (cname.find("i16") != std::string::npos);
            st32(coerce_bits(&b, arg(2), 32, false), NV_ICB_OFF_P0);
            st32(nir_imm_int(&b, is16 ? 0 : 1), NV_ICB_OFF_P1);
            st32(coerce_bits(&b, arg(3), 32, false), NV_ICB_OFF_P2);
            st32(nir_imm_int(&b, 0), NV_ICB_OFF_P3);
            st64(coerce_bits(&b, arg(4), 64, false), NV_ICB_OFF_INDEX_VA);
            st64(nir_imm_int64(&b, 0x100000000ull), NV_ICB_OFF_INDEX_SIZE);
            st32(coerce_bits(&b, arg(5), 32, false), NV_ICB_OFF_P4);
            st32(coerce_bits(&b, arg(6), 32, true), NV_ICB_OFF_P5);
            st32(coerce_bits(&b, arg(7), 32, false), NV_ICB_OFF_P6);
            st32(nir_imm_int(&b, NV_ICB_CMD_DRAW_INDEXED), NV_ICB_OFF_CMD_TYPE);
            return;
        }
    }

    // Function constant & uniformity / compiler hint intrinsics
    if (cname.find("air.get_function_constant") == 0 && inst.operands.size() >= 2) {
        const AirValue *iv = get_value(mod, &fn, inst.operands[1]);
        const uint32_t fc_idx = (iv && iv->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(iv->int_val) : 0u;
        bind_val(inst.result_val, lookup_function_constant(fc_idx, inst.type_id));
        return;
    }
    if (cname.find("air.is_function_constant_defined") == 0 && inst.operands.size() >= 2) {
        const bool is_def = defined_func_const_globals.count(inst.operands[1]) > 0;
        bind_val(inst.result_val, coerce_bits(&b, nir_imm_bool(&b, is_def), scalar_bit_size(mod, inst.type_id), false));
        return;
    }
    if (cname.find("air.normalize_function_constant_predicate") == 0 && inst.operands.size() >= 2) {
        nir_def *nz = nir_ine_imm(&b, arg(0), 0);
        bind_val(inst.result_val, coerce_bits(&b, nz, scalar_bit_size(mod, inst.type_id), false));
        return;
    }
    if (cname.find("air.is_uniform") == 0 && inst.operands.size() >= 2) {
        bind_val(inst.result_val, arg(0));
        return;
    }
    if (cname.find("llvm.expect.") == 0 && inst.operands.size() >= 2) {
        bind_val(inst.result_val, arg(0));
        return;
    }
    if (cname == "llvm.assume" ||
        cname.find("llvm.lifetime.") == 0 ||
        cname.find("llvm.dbg.") == 0 ||
        cname.find("llvm.invariant.") == 0) {
        return;
    }
    if ((cname.find("llvm.memcpy.") == 0 || cname.find("llvm.memmove.") == 0) && inst.operands.size() >= 4) {
        const uint32_t dst_vid = inst.operands[1];
        const uint32_t src_vid = inst.operands[2];
        const AirValue *lv = get_value(mod, &fn, inst.operands[3]);
        uint64_t len = (lv && lv->kind == ValueKind::ConstInt) ? lv->int_val : 0ULL;
        if (len == 0ULL || len > 4096ULL) {
            return;
        }
        const uint32_t dst_as = get_ptr_space(dst_vid);
        const uint32_t src_as = get_ptr_space(src_vid);
        ConstGlobalPtr src_cg;
        const bool src_is_cg = resolve_const_global_ptr(src_vid, src_cg);
        const bool src_is_cg_temp = src_is_cg && is_const_global_temp(src_cg.root_gid);
        const unsigned dst_pbits = is_32bit_addrspace(dst_as) ? 32u : 64u;
        const unsigned src_pbits = (is_32bit_addrspace(src_as) || src_is_cg_temp) ? 32u : 64u;
        nir_def *dst_base = coerce_bits(&b, get_val(dst_vid), dst_pbits, false);
        nir_def *src_base = coerce_bits(&b, get_val(src_vid), src_pbits, false);

        // Combine call-site PARAMATTR align, legacy 5-arg align, and proven pointer alignment, clamped by
        // ptr_max_align.
        uint32_t explicit_align = 0u;
        if (inst.operands.size() >= 6) {
            const AirValue *av = get_value(mod, &fn, inst.operands[4]);
            if (av && av->kind == ValueKind::ConstInt && av->int_val > 0ULL) {
                explicit_align = static_cast<uint32_t>(std::min<uint64_t>(av->int_val, 16ULL));
            }
        }
        const AirParamAttr dst_pa = mod.get_param_attr(inst.param_attr_id, 1u);
        const AirParamAttr src_pa = mod.get_param_attr(inst.param_attr_id, 2u);
        const uint32_t dst_raw = std::max({explicit_align, dst_pa.align, get_known_ptr_align(dst_vid)});
        const uint32_t dst_align =
            dst_raw ? std::max<uint32_t>(
                          1u, std::min<uint32_t>(std::min<uint32_t>(dst_raw, 16u), get_ptr_max_align(dst_vid)))
                    : 1u;
        const uint32_t src_raw = std::max({explicit_align, src_pa.align, get_known_ptr_align(src_vid)});
        const uint32_t src_align =
            (src_is_cg && src_cg.is_static)
                ? 16u
                : (src_raw ? std::max<uint32_t>(
                                 1u, std::min<uint32_t>(std::min<uint32_t>(src_raw, 16u), get_ptr_max_align(src_vid)))
                           : 1u);
        const uint32_t copy_align = std::min(dst_align, src_align);
        const bool src_is_ro = (src_as == kAddrSpaceConstant) || (readonly_ptrs.count(src_vid) != 0);

        const bool is_memmove = (cname.find("llvm.memmove.") == 0);
        struct CopyChunk {
            uint64_t off;
            unsigned step_bytes;
            nir_def *val;
        };
        std::vector<CopyChunk> deferred_stores;

        uint64_t off = 0;
        while (off < len) {
            const uint64_t rem = len - off;
            unsigned step_bytes = 1u;
            unsigned comps = 1u;
            unsigned bits = 8u;
            if (rem >= 16u && copy_align >= 16u && (off & 15u) == 0u) {
                step_bytes = 16u;
                comps = 4u;
                bits = 32u;
            } else if (rem >= 8u && copy_align >= 8u && (off & 7u) == 0u) {
                step_bytes = 8u;
                comps = 2u;
                bits = 32u;
            } else if (rem >= 4u && copy_align >= 4u && (off & 3u) == 0u) {
                step_bytes = 4u;
                comps = 1u;
                bits = 32u;
            } else if (rem >= 2u && copy_align >= 2u && (off & 1u) == 0u) {
                step_bytes = 2u;
                comps = 1u;
                bits = 16u;
            }
            nir_def *val = nullptr;
            if (src_is_cg) {
                if (src_cg.is_static) {
                    const auto &bytes = const_global_bytes[src_cg.root_gid];
                    const size_t boff = static_cast<size_t>(src_cg.static_byte_off + off);
                    val = (boff < bytes.size())
                              ? bytes_to_nir_imm(bytes.data() + boff, bytes.size() - boff, comps, bits)
                              : nir_replicate(&b, nir_imm_intN_t(&b, 0, bits), comps);
                } else {
                    bool is_temp = false;
                    ensure_const_global_backing(src_cg.root_gid, is_temp);
                    nir_def *saddr = nir_iadd_imm(&b, src_base, static_cast<int64_t>(off));
                    val = is_temp
                              ? load_from_const_temp_var(
                                    const_global_temp_vars[src_cg.root_gid], saddr, comps, bits, step_bytes)
                              : emit_load_global(&b, comps, bits, coerce_bits(&b, saddr, 64u, false), step_bytes, true);
                }
            } else {
                nir_def *saddr = nir_iadd_imm(&b, src_base, static_cast<int64_t>(off));
                if (src_as == kAddrSpaceObjectPayload) {
                    val = emit_load_task_payload(&b, comps, bits, saddr, step_bytes);
                } else if (src_as == kAddrSpaceThreadgroup) {
                    val = emit_load_shared(&b, comps, bits, saddr, step_bytes);
                } else if (src_as == kAddrSpacePrivate) {
                    val = emit_load_scratch(&b, comps, bits, saddr, step_bytes);
                } else {
                    val = emit_load_global(&b, comps, bits, saddr, step_bytes, src_is_ro);
                }
            }
            if (is_memmove) {
                deferred_stores.push_back({off, step_bytes, val});
            } else {
                nir_def *daddr = nir_iadd_imm(&b, dst_base, static_cast<int64_t>(off));
                if (dst_as == kAddrSpaceObjectPayload) {
                    emit_store_task_payload(&b, val, daddr, step_bytes);
                } else if (dst_as == kAddrSpaceThreadgroup) {
                    emit_store_shared(&b, val, daddr, step_bytes);
                } else if (dst_as == kAddrSpacePrivate) {
                    emit_store_scratch(&b, val, daddr, step_bytes);
                } else {
                    emit_store_global(&b, val, daddr, step_bytes);
                }
            }
            off += step_bytes;
        }
        for (const auto &c : deferred_stores) {
            nir_def *daddr = nir_iadd_imm(&b, dst_base, static_cast<int64_t>(c.off));
            if (dst_as == kAddrSpaceObjectPayload) {
                emit_store_task_payload(&b, c.val, daddr, c.step_bytes);
            } else if (dst_as == kAddrSpaceThreadgroup) {
                emit_store_shared(&b, c.val, daddr, c.step_bytes);
            } else if (dst_as == kAddrSpacePrivate) {
                emit_store_scratch(&b, c.val, daddr, c.step_bytes);
            } else {
                emit_store_global(&b, c.val, daddr, c.step_bytes);
            }
        }
        return;
    }
    if (cname.find("llvm.memset.") == 0 && inst.operands.size() >= 4) {
        const uint32_t dst_vid = inst.operands[1];
        const AirValue *lv = get_value(mod, &fn, inst.operands[3]);
        uint64_t len = (lv && lv->kind == ValueKind::ConstInt) ? lv->int_val : 0ULL;
        if (len == 0ULL || len > 4096ULL) {
            return;
        }
        const uint32_t dst_as = get_ptr_space(dst_vid);
        const unsigned dst_pbits = is_32bit_addrspace(dst_as) ? 32u : 64u;
        nir_def *dst_base = coerce_bits(&b, get_val(dst_vid), dst_pbits, false);
        nir_def *fill8 = coerce_bits(&b, get_val(inst.operands[2]), 8u, false);
        nir_def *fill16 = nir_imul_imm(&b, nir_u2u16(&b, fill8), 0x0101);
        nir_def *fill32 = nir_imul_imm(&b, nir_u2u32(&b, fill8), 0x01010101);
        nir_def *fill64 = nir_replicate(&b, fill32, 2);
        nir_def *fill128 = nir_replicate(&b, fill32, 4);
        uint32_t explicit_align = 0u;
        if (inst.operands.size() >= 6) {
            const AirValue *av = get_value(mod, &fn, inst.operands[4]);
            if (av && av->kind == ValueKind::ConstInt && av->int_val > 0ULL) {
                explicit_align = static_cast<uint32_t>(std::min<uint64_t>(av->int_val, 16ULL));
            }
        }
        const AirParamAttr dst_pa = mod.get_param_attr(inst.param_attr_id, 1u);
        const uint32_t dst_raw = std::max({explicit_align, dst_pa.align, get_known_ptr_align(dst_vid)});
        const uint32_t dst_align =
            dst_raw ? std::max<uint32_t>(
                          1u, std::min<uint32_t>(std::min<uint32_t>(dst_raw, 16u), get_ptr_max_align(dst_vid)))
                    : 1u;
        uint64_t off = 0;
        while (off < len) {
            const uint64_t rem = len - off;
            unsigned step_bytes = 1u;
            nir_def *v = fill8;
            if (rem >= 16u && dst_align >= 16u && (off & 15u) == 0u) {
                step_bytes = 16u;
                v = fill128;
            } else if (rem >= 8u && dst_align >= 8u && (off & 7u) == 0u) {
                step_bytes = 8u;
                v = fill64;
            } else if (rem >= 4u && dst_align >= 4u && (off & 3u) == 0u) {
                step_bytes = 4u;
                v = fill32;
            } else if (rem >= 2u && dst_align >= 2u && (off & 1u) == 0u) {
                step_bytes = 2u;
                v = fill16;
            }
            nir_def *daddr = nir_iadd_imm(&b, dst_base, static_cast<int64_t>(off));
            if (dst_as == kAddrSpaceObjectPayload) {
                emit_store_task_payload(&b, v, daddr, step_bytes);
            } else if (dst_as == kAddrSpaceThreadgroup) {
                emit_store_shared(&b, v, daddr, step_bytes);
            } else if (dst_as == kAddrSpacePrivate) {
                emit_store_scratch(&b, v, daddr, step_bytes);
            } else {
                emit_store_global(&b, v, daddr, step_bytes);
            }
            off += step_bytes;
        }
        return;
    }

    // Apple AIR conversions: air.convert.{f,s,u}.<dst>.{f,s,u}.<src>
    if (cname.find("air.convert.") == 0 && inst.operands.size() >= 2) {
        const AirValue *sv = get_value(mod, &fn, inst.operands[1]);
        const bool src_bf16 = (sv && is_bfloat_type(sv->type_id)) ||
                              (cname.rfind(".bf16") != std::string::npos && cname.rfind(".bf16") > 12);
        const bool dst_bf16 = is_bfloat_type(inst.type_id);
        nir_def *src = src_bf16 ? bf16_to_f32(arg(0)) : arg(0);
        const unsigned dst_bits = scalar_bit_size(mod, inst.type_id);
        const unsigned f_dst_bits = dst_bf16 ? 32u : dst_bits;
        const bool dst_f = cname.find("air.convert.f.") == 0;
        const bool dst_s = cname.find("air.convert.s.") == 0;
        const bool src_f = src_bf16 || (cname.find(".f.") != std::string::npos && cname.rfind(".f.") > 12);
        const bool src_s = cname.find(".s.") != std::string::npos && cname.rfind(".s.") > 12;
        nir_def *res = nullptr;
        if (dst_f && src_f) {
            res = (src->bit_size == f_dst_bits) ? src : nir_f2fN(&b, src, f_dst_bits);
        } else if (dst_f && src_s) {
            res = (src->bit_size == 1) ? nir_b2fN(&b, src, f_dst_bits) : nir_i2fN(&b, src, f_dst_bits);
        } else if (dst_f) {
            res = (src->bit_size == 1) ? nir_b2fN(&b, src, f_dst_bits) : nir_u2fN(&b, src, f_dst_bits);
        } else if (dst_s && src_f) {
            res = (dst_bits == 1) ? nir_fneu_imm(&b, src, 0.0) : nir_f2iN(&b, src, dst_bits);
        } else if (!dst_s && src_f) {
            res = (dst_bits == 1) ? nir_fneu_imm(&b, src, 0.0) : nir_f2uN(&b, src, dst_bits);
        } else {
            res = coerce_bits(&b, src, dst_bits, src_s);
        }
        if (cname.find(".sat.") != std::string::npos && dst_f) {
            res = nir_fsat(&b, res);
        }
        if (dst_bf16 && res->bit_size == 32u) {
            res = f32_to_bf16(res);
        }
        bind_val(inst.result_val, res);
        return;
    }

    // Quad-group intrinsics (4-lane aligned subgroups within each 32-lane warp).
    if (cname.find("air.quad_") == 0 && inst.operands.size() >= 3) {
        nir_def *val = arg(0);
        nir_def *p = coerce_bits(&b, arg(1), 32, false);
        if (cname.find("air.quad_broadcast") == 0 ||
            (cname.find("air.quad_shuffle.") == 0 || cname == "air.quad_shuffle")) {
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_quad_broadcast, val, nir_iand_imm(&b, p, 3)));
            return;
        }
        if (cname.find("air.quad_shuffle_xor") == 0) {
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle_xor, val, nir_iand_imm(&b, p, 3)));
            return;
        }
        if (cname.find("air.quad_shuffle_rotate_down") == 0) {
            nir_def *qidx = nir_iand_imm(&b, nir_load_subgroup_invocation(&b), 3);
            nir_def *dst_q = nir_iand_imm(&b, nir_iadd(&b, qidx, p), 3);
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_quad_broadcast, val, dst_q));
            return;
        }
        if (cname.find("air.quad_shuffle_rotate_up") == 0) {
            nir_def *qidx = nir_iand_imm(&b, nir_load_subgroup_invocation(&b), 3);
            nir_def *dst_q = nir_iand_imm(&b, nir_isub(&b, qidx, p), 3);
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_quad_broadcast, val, dst_q));
            return;
        }
        if (cname.find("air.quad_shuffle_down") == 0) {
            nir_def *qidx = nir_iand_imm(&b, nir_load_subgroup_invocation(&b), 3);
            nir_def *dst_q = nir_umin(&b, nir_iadd(&b, qidx, p), nir_imm_int(&b, 3));
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_quad_broadcast, val, dst_q));
            return;
        }
        if (cname.find("air.quad_shuffle_up") == 0) {
            nir_def *qidx = nir_iand_imm(&b, nir_load_subgroup_invocation(&b), 3);
            nir_def *dst_q = nir_bcsel(&b, nir_uge(&b, qidx, p), nir_isub(&b, qidx, p), nir_imm_int(&b, 0));
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_quad_broadcast, val, dst_q));
            return;
        }
    }

    // Simdgroup / Subgroup intrinsics
    if (cname.find("air.simd_") == 0) {
        const bool is_f = is_float_type(mod, inst.type_id);
        const bool is_s = cname.find(".s.") != std::string::npos;
        if (cname.find("air.simd_ballot") == 0) {
            nir_def *cond = coerce_bits(&b, arg(0), 1, false);
            nir_def *ballot32 = nir_ballot(&b, 1, 32, cond);
            bind_val(inst.result_val, coerce_bits(&b, ballot32, scalar_bit_size(mod, inst.type_id), false));
            return;
        }
        if (cname.find("air.simd_all") == 0) {
            bind_val(inst.result_val,
                     coerce_bits(&b,
                                 nir_vote_all(&b, 1, coerce_bits(&b, arg(0), 1, false)),
                                 scalar_bit_size(mod, inst.type_id),
                                 false));
            return;
        }
        if (cname.find("air.simd_any") == 0) {
            bind_val(inst.result_val,
                     coerce_bits(&b,
                                 nir_vote_any(&b, 1, coerce_bits(&b, arg(0), 1, false)),
                                 scalar_bit_size(mod, inst.type_id),
                                 false));
            return;
        }
        if (cname.find("air.simd_is_first") == 0) {
            bind_val(inst.result_val, coerce_bits(&b, nir_elect(&b, 1), scalar_bit_size(mod, inst.type_id), false));
            return;
        }
        if ((cname.find("air.simd_shuffle_and_fill_down") == 0 || cname.find("air.simd_shuffle_and_fill_up") == 0) &&
            inst.operands.size() >= 4) {
            const bool is_down = cname.find("_down") != std::string::npos;
            nir_def *data = arg(0);
            nir_def *fill = arg(1);
            nir_def *delta = coerce_bits(&b, arg(2), 32, false);
            nir_def *modulo = (inst.operands.size() >= 5) ? coerce_bits(&b, arg(3), 32, false) : nir_imm_int(&b, 32);
            nir_def *lane = nir_load_subgroup_invocation(&b);
            nir_def *pos = nir_umod(&b, lane, modulo);
            nir_def *base = nir_isub(&b, lane, pos);
            nir_def *use_fill = is_down ? nir_uge(&b, nir_iadd(&b, pos, delta), modulo) : nir_ult(&b, pos, delta);
            nir_def *in_mod =
                is_down
                    ? nir_bcsel(&b, use_fill, nir_isub(&b, nir_iadd(&b, pos, delta), modulo), nir_iadd(&b, pos, delta))
                    : nir_bcsel(&b, use_fill, nir_isub(&b, nir_iadd(&b, pos, modulo), delta), nir_isub(&b, pos, delta));
            nir_def *src_lane = nir_iadd(&b, base, in_mod);
            nir_def *d_shfl = emit_shuffle(&b, nir_intrinsic_shuffle, data, src_lane);
            nir_def *f_shfl = emit_shuffle(&b, nir_intrinsic_shuffle, fill, src_lane);
            bind_val(inst.result_val, nir_bcsel(&b, use_fill, f_shfl, d_shfl));
            return;
        }
        if (cname.find("air.simd_shuffle_rotate_down") == 0) {
            nir_def *lane = nir_load_subgroup_invocation(&b);
            nir_def *dst_l = nir_iand_imm(&b, nir_iadd(&b, lane, coerce_bits(&b, arg(1), 32, false)), 31);
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle, arg(0), dst_l));
            return;
        }
        if (cname.find("air.simd_shuffle_rotate_up") == 0) {
            nir_def *lane = nir_load_subgroup_invocation(&b);
            nir_def *dst_l = nir_iand_imm(&b, nir_isub(&b, lane, coerce_bits(&b, arg(1), 32, false)), 31);
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle, arg(0), dst_l));
            return;
        }
        if (cname.find("air.simd_shuffle_xor") == 0) {
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle_xor, arg(0), arg(1)));
            return;
        }
        if (cname.find("air.simd_shuffle_up") == 0) {
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle_up, arg(0), arg(1)));
            return;
        }
        if (cname.find("air.simd_shuffle_down") == 0) {
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle_down, arg(0), arg(1)));
            return;
        }
        if (cname.find("air.simd_shuffle") == 0) {
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle, arg(0), arg(1)));
            return;
        }
        if (cname.find("air.simd_broadcast_first") == 0) {
            nir_def *v = arg(0);
            const unsigned orig_bits = v->bit_size;
            nir_def *w = (orig_bits < 32) ? nir_u2u32(&b, v) : v;
            nir_def *r = nir_read_first_invocation(&b, w);
            bind_val(inst.result_val, (orig_bits < 32) ? nir_u2uN(&b, r, orig_bits) : r);
            return;
        }
        if (cname.find("air.simd_broadcast") == 0) {
            bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_read_invocation, arg(0), arg(1)));
            return;
        }
        if (cname.find("air.simd_prefix_exclusive_sum") == 0) {
            bind_val(
                inst.result_val,
                emit_subgroup_scan_reduce(&b, nir_intrinsic_exclusive_scan, is_f ? nir_op_fadd : nir_op_iadd, arg(0)));
            return;
        }
        if (cname.find("air.simd_prefix_inclusive_sum") == 0) {
            bind_val(
                inst.result_val,
                emit_subgroup_scan_reduce(&b, nir_intrinsic_inclusive_scan, is_f ? nir_op_fadd : nir_op_iadd, arg(0)));
            return;
        }
        if (cname.find("air.simd_prefix_exclusive_product") == 0) {
            bind_val(
                inst.result_val,
                emit_subgroup_scan_reduce(&b, nir_intrinsic_exclusive_scan, is_f ? nir_op_fmul : nir_op_imul, arg(0)));
            return;
        }
        if (cname.find("air.simd_prefix_inclusive_product") == 0) {
            bind_val(
                inst.result_val,
                emit_subgroup_scan_reduce(&b, nir_intrinsic_inclusive_scan, is_f ? nir_op_fmul : nir_op_imul, arg(0)));
            return;
        }
        if (cname.find("air.simd_sum") == 0) {
            bind_val(inst.result_val,
                     emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, is_f ? nir_op_fadd : nir_op_iadd, arg(0)));
            return;
        }
        if (cname.find("air.simd_product") == 0) {
            bind_val(inst.result_val,
                     emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, is_f ? nir_op_fmul : nir_op_imul, arg(0)));
            return;
        }
        if (cname.find("air.simd_min") == 0) {
            const nir_op rop = is_f ? nir_op_fmin : (is_s ? nir_op_imin : nir_op_umin);
            bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, rop, arg(0)));
            return;
        }
        if (cname.find("air.simd_max") == 0) {
            const nir_op rop = is_f ? nir_op_fmax : (is_s ? nir_op_imax : nir_op_umax);
            bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, rop, arg(0)));
            return;
        }
        if (cname.find("air.simd_and") == 0) {
            bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, nir_op_iand, arg(0)));
            return;
        }
        if (cname.find("air.simd_or") == 0) {
            bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, nir_op_ior, arg(0)));
            return;
        }
        if (cname.find("air.simd_xor") == 0) {
            bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, nir_op_ixor, arg(0)));
            return;
        }
    }

    if (cname.find("air.atomic.fence") == 0) {
        unsigned modes = nir_var_mem_shared | nir_var_mem_global;
        mesa_scope mem_scope = SCOPE_DEVICE;
        if (inst.operands.size() >= 2) {
            const AirValue *fv = get_value(mod, &fn, inst.operands[1]);
            if (fv && (fv->kind == ValueKind::ConstInt || fv->kind == ValueKind::ConstNull)) {
                const uint64_t mf = (fv->kind == ValueKind::ConstInt) ? fv->int_val : 0ULL;
                modes = 0u;
                if (mf & 0x1ULL)
                    modes |= nir_var_mem_global;
                if (mf & 0x2ULL)
                    modes |= nir_var_mem_shared;
                if (mf & 0x4ULL)
                    modes |= nir_var_mem_global | nir_var_image;
                if (mf & 0x8ULL)
                    modes |= nir_var_mem_shared;
                if (mf & 0x10ULL)
                    modes |= nir_var_mem_task_payload;
            }
        }
        if (inst.operands.size() >= 4) {
            const AirValue *sv = get_value(mod, &fn, inst.operands[3]);
            if (sv && (sv->kind == ValueKind::ConstInt || sv->kind == ValueKind::ConstNull)) {
                const uint64_t sc = (sv->kind == ValueKind::ConstInt) ? sv->int_val : 0ULL;
                if (sc == 0ULL)
                    mem_scope = SCOPE_INVOCATION;
                else if (sc == 1ULL)
                    mem_scope = SCOPE_WORKGROUP;
                else if (sc == 2ULL)
                    mem_scope = SCOPE_DEVICE;
                else if (sc == 4ULL)
                    mem_scope = SCOPE_SUBGROUP;
            }
        }
        if (modes != 0u) {
            emit_barrier(&b, SCOPE_NONE, mem_scope, static_cast<nir_variable_mode>(modes));
        }
        return;
    }

    if (cname.find("air.atomic.") == 0 && inst.operands.size() >= 2) {
        uint32_t aspace = get_ptr_space(inst.operands[1]);
        if (aspace != kAddrSpaceObjectPayload && cname.find(".local.") != std::string::npos) {
            aspace = kAddrSpaceThreadgroup;
        }
        const bool is_32 = (aspace == kAddrSpaceThreadgroup || aspace == kAddrSpaceObjectPayload);
        nir_def *ptr = coerce_bits(&b, arg(0), is_32 ? 32 : 64, false);
        if (cname.find(".load.") != std::string::npos) {
            const unsigned bits = scalar_bit_size(mod, inst.type_id);
            const uint32_t align =
                std::min<uint32_t>(std::max<uint32_t>(1u, bits / 8u), get_ptr_max_align(inst.operands[1]));
            nir_def *v = (aspace == kAddrSpaceObjectPayload) ? emit_load_task_payload(&b, 1, bits, ptr, align)
                         : (aspace == kAddrSpaceThreadgroup) ? emit_load_shared(&b, 1, bits, ptr, align, true)
                                                             : emit_load_global(&b, 1, bits, ptr, align, false, true);
            bind_val(inst.result_val, v);
            return;
        }
        if (cname.find(".store.") != std::string::npos && inst.operands.size() >= 3) {
            nir_def *v = arg(1);
            const uint32_t align =
                std::min<uint32_t>(std::max<uint32_t>(1u, v->bit_size / 8u), get_ptr_max_align(inst.operands[1]));
            if (aspace == kAddrSpaceObjectPayload)
                emit_store_task_payload(&b, v, ptr, align);
            else if (aspace == kAddrSpaceThreadgroup)
                emit_store_shared(&b, v, ptr, align, true);
            else
                emit_store_global(&b, v, ptr, align, true);
            return;
        }
        if (cname.find(".cmpxchg.") != std::string::npos && inst.operands.size() >= 4) {
            const uint32_t exp_vid = inst.operands[2];
            nir_def *desired = arg(2);
            const AirValue *exp_av = get_value(mod, &fn, exp_vid);
            const bool exp_is_ptr =
                (alloca_paths.count(exp_vid) > 0) || (exp_av &&
                                                      exp_av->type_id < mod.types.size() &&
                                                      (mod.types[exp_av->type_id].kind == TypeKind::Pointer ||
                                                       mod.types[exp_av->type_id].kind == TypeKind::OpaquePointer));
            if (exp_is_ptr) {
                const unsigned ebits = desired->bit_size;
                const uint32_t ealign =
                    std::min<uint32_t>(std::max<uint32_t>(1u, ebits / 8u), get_ptr_max_align(exp_vid));
                nir_def *exp_val = nullptr;
                auto ap = alloca_paths.find(exp_vid);
                nir_deref_instr *exp_deref =
                    (ap != alloca_paths.end()) ? materialize_alloca_deref(ap->second) : nullptr;
                const uint32_t exp_as = get_ptr_space(exp_vid);
                if (exp_deref) {
                    exp_val = coerce_bits(&b, nir_load_deref(&b, exp_deref), ebits, false);
                } else if (exp_as == kAddrSpaceThreadgroup) {
                    exp_val = emit_load_shared(&b, 1, ebits, coerce_bits(&b, get_val(exp_vid), 32, false), ealign);
                } else if (exp_as == kAddrSpaceObjectPayload) {
                    exp_val =
                        emit_load_task_payload(&b, 1, ebits, coerce_bits(&b, get_val(exp_vid), 32, false), ealign);
                } else if (exp_as == kAddrSpacePrivate) {
                    exp_val = emit_load_scratch(&b, 1, ebits, coerce_bits(&b, get_val(exp_vid), 32, false), ealign);
                } else {
                    exp_val =
                        emit_load_global(&b, 1, ebits, coerce_bits(&b, get_val(exp_vid), 64, false), ealign, false);
                }
                nir_def *oldv = emit_atomic_cmpxchg_space(&b, aspace, ptr, exp_val, desired);
                nir_def *succeeded = nir_ieq(&b, oldv, exp_val);
                // Only write back *expected = oldv on CAS failure per Metal/C++ atomic semantics.
                nir_push_if(&b, nir_inot(&b, succeeded));
                if (exp_deref) {
                    const unsigned dbits = glsl_get_bit_size(exp_deref->type);
                    nir_store_deref(&b, exp_deref, coerce_bits(&b, oldv, dbits, false), 1u);
                } else if (exp_as == kAddrSpaceThreadgroup) {
                    emit_store_shared(&b, oldv, coerce_bits(&b, get_val(exp_vid), 32, false), ealign);
                } else if (exp_as == kAddrSpaceObjectPayload) {
                    emit_store_task_payload(&b, oldv, coerce_bits(&b, get_val(exp_vid), 32, false), ealign);
                } else if (exp_as == kAddrSpacePrivate) {
                    emit_store_scratch(&b, oldv, coerce_bits(&b, get_val(exp_vid), 32, false), ealign);
                } else {
                    emit_store_global(&b, oldv, coerce_bits(&b, get_val(exp_vid), 64, false), ealign);
                }
                nir_pop_if(&b, nullptr);
                if (inst.result_val != kInvalidId) {
                    if (is_aggregate_type(mod, inst.type_id)) {
                        AggValue av;
                        av.fields.assign({oldv, succeeded});
                        bind_agg(inst.result_val, av);
                    } else if (scalar_bit_size(mod, inst.type_id) == 1u) {
                        bind_val(inst.result_val, succeeded);
                    } else {
                        bind_val(inst.result_val, oldv);
                    }
                }
                return;
            }
            nir_def *oldv = emit_atomic_cmpxchg_space(&b, aspace, ptr, arg(1), desired);
            if (inst.result_val != kInvalidId) {
                bind_val(inst.result_val, oldv);
            }
            return;
        }
        nir_atomic_op aop = nir_atomic_op_iadd;
        const bool is_f = is_float_type(mod, inst.type_id) || (cname.find(".f32") != std::string::npos);
        const bool is_u = cname.find(".u.") != std::string::npos;
        if (cname.find(".xchg.") != std::string::npos)
            aop = nir_atomic_op_xchg;
        else if (cname.find(".add.") != std::string::npos)
            aop = is_f ? nir_atomic_op_fadd : nir_atomic_op_iadd;
        else if (cname.find(".sub.") != std::string::npos)
            aop = is_f ? nir_atomic_op_fadd : nir_atomic_op_iadd;
        else if (cname.find(".min.") != std::string::npos)
            aop = is_f ? nir_atomic_op_fmin : (is_u ? nir_atomic_op_umin : nir_atomic_op_imin);
        else if (cname.find(".max.") != std::string::npos)
            aop = is_f ? nir_atomic_op_fmax : (is_u ? nir_atomic_op_umax : nir_atomic_op_imax);
        else if (cname.find(".and.") != std::string::npos)
            aop = nir_atomic_op_iand;
        else if (cname.find(".or.") != std::string::npos)
            aop = nir_atomic_op_ior;
        else if (cname.find(".xor.") != std::string::npos)
            aop = nir_atomic_op_ixor;
        nir_def *rhs = arg(1);
        if (cname.find(".sub.") != std::string::npos) {
            rhs = is_f ? nir_fneg(&b, rhs) : nir_ineg(&b, rhs);
        }
        nir_def *oldv = emit_atomic_op_space(&b, aspace, aop, ptr, rhs, target_sm);
        if (inst.result_val != kInvalidId) {
            bind_val(inst.result_val, oldv);
        }
        return;
    }

    // Derivatives (Fragment)
    if (cname.find("air.dfdx") == 0) {
        bind_val(inst.result_val, nir_ddx(&b, arg(0)));
        return;
    }
    if (cname.find("air.dfdy") == 0) {
        bind_val(inst.result_val, nir_ddy(&b, arg(0)));
        return;
    }
    if (cname.find("air.fwidth") == 0) {
        nir_def *x = arg(0);
        bind_val(inst.result_val, nir_fadd(&b, nir_fabs(&b, nir_ddx(&b, x)), nir_fabs(&b, nir_ddy(&b, x))));
        return;
    }

    // Math & ALU intrinsics (air.fast_*, air.precise_*, air.*, llvm.*)
    std::string m = cname;
    const bool is_fast_prefix = (m.find("air.fast_") == 0);
    const bool is_precise_prefix = (m.find("air.precise_") == 0);
    if (is_fast_prefix)
        m = m.substr(9);
    else if (is_precise_prefix)
        m = m.substr(12);
    else if (m.find("air.") == 0)
        m = m.substr(4);
    else if (m.find("llvm.") == 0)
        m = m.substr(5);

    const uint32_t saved_fp = b.fp_math_ctrl;
    const bool is_fast_call = is_fast_prefix || (!is_precise_prefix && ((inst.fast_math & (0x01u | 0x10u)) != 0u));
    if (is_precise_prefix) {
        b.fp_math_ctrl = nir_fp_no_fast_math;
    } else if (is_fast_prefix) {
        b.fp_math_ctrl = nir_fp_fast_math;
    } else if (inst.fast_math != 0u) {
        b.fp_math_ctrl = air_fmf_to_nir_fp_ctrl(inst.fast_math);
    }

    const auto raw_arg = arg;
    {
        auto arg = [&](size_t idx) -> nir_def * {
            nir_def *v = raw_arg(idx);
            if (1 + idx < inst.operands.size()) {
                const AirValue *ov = get_value(mod, &fn, inst.operands[1 + idx]);
                if (ov && is_bfloat_type(ov->type_id) && v->bit_size == 16u) {
                    return bf16_to_f32(v);
                }
            }
            return v;
        };

        nir_def *res = nullptr;
        if (m.find("divide.") == 0) {
            nir_def *num = arg(0), *den = arg(1);
            if (is_fast_call && num->bit_size <= 32u) {
                res = nir_fmul(&b, num, nir_frcp(&b, den));
            } else {
                res = nir_fdiv(&b, num, den);
            }
        } else if (m.find("recip.") == 0) {
            nir_def *x = arg(0);
            if (is_fast_call && x->bit_size <= 32u) {
                res = nir_frcp(&b, x);
            } else {
                res = nir_fdiv(&b, nir_imm_floatN_t(&b, 1.0, x->bit_size), x);
            }
        } else if (m.find("fmin3.") == 0 || m == "fmin3") {
            res = nir_fmin(&b, nir_fmin(&b, arg(0), arg(1)), arg(2));
        } else if (m.find("fmax3.") == 0 || m == "fmax3") {
            res = nir_fmax(&b, nir_fmax(&b, arg(0), arg(1)), arg(2));
        } else if (m.find("fmedian3.") == 0) {
            nir_def *a = arg(0), *x = arg(1), *c = arg(2);
            res = nir_fmax(&b, nir_fmin(&b, a, x), nir_fmin(&b, nir_fmax(&b, a, x), c));
        } else if (m.find("fmin.") == 0 || m.find("minnum.") == 0) {
            res = nir_fmin(&b, arg(0), arg(1));
        } else if (m.find("fmax.") == 0 || m.find("maxnum.") == 0) {
            res = nir_fmax(&b, arg(0), arg(1));
        } else if (m.find("min.u.") == 0 || m.find("umin.") == 0) {
            res = nir_umin(&b, arg(0), arg(1));
        } else if (m.find("min.s.") == 0 || m.find("smin.") == 0) {
            res = nir_imin(&b, arg(0), arg(1));
        } else if (m.find("max.u.") == 0 || m.find("umax.") == 0) {
            res = nir_umax(&b, arg(0), arg(1));
        } else if (m.find("max.s.") == 0 || m.find("smax.") == 0) {
            res = nir_imax(&b, arg(0), arg(1));
        } else if (m.find("clamp.") == 0 || m.find("fclamp.") == 0) {
            if (is_float_type(mod, inst.type_id)) {
                res = nir_fmin(&b, nir_fmax(&b, arg(0), arg(1)), arg(2));
            } else if (m.find(".s.") != std::string::npos) {
                res = nir_imin(&b, nir_imax(&b, arg(0), arg(1)), arg(2));
            } else {
                res = nir_umin(&b, nir_umax(&b, arg(0), arg(1)), arg(2));
            }
        } else if (m.find("saturate.") == 0) {
            res = nir_fsat(&b, arg(0));
        } else if (m.find("fma.") == 0 || m.find("fmuladd.") == 0 || m.find("mad.") == 0) {
            res = nir_ffma(&b, arg(0), arg(1), arg(2));
        } else if (m.find("fabs.") == 0) {
            res = nir_fabs(&b, arg(0));
        } else if (m.find("abs.") == 0) {
            res = is_float_type(mod, inst.type_id) ? nir_fabs(&b, arg(0)) : nir_iabs(&b, arg(0));
        } else if (m.find("floor.") == 0) {
            res = nir_ffloor(&b, arg(0));
        } else if (m.find("ceil.") == 0) {
            res = nir_fceil(&b, arg(0));
        } else if (m.find("trunc.") == 0) {
            res = nir_ftrunc(&b, arg(0));
        } else if (m.find("rint.") == 0 || m.find("roundeven.") == 0) {
            res = nir_fround_even(&b, arg(0));
        } else if (m.find("round.") == 0) {
            res = nir_fround_even(&b, arg(0));
        } else if (m.find("fract.") == 0) {
            res = nir_ffract(&b, arg(0));
        } else if (m.find("rsqrt.") == 0) {
            res = nir_frsq(&b, arg(0));
        } else if (m.find("sqrt.") == 0) {
            res = nir_fsqrt(&b, arg(0));
        } else if (m.find("sinpi.") == 0) {
            res = nir_fsin(&b, nir_fmul_imm(&b, arg(0), 3.14159265358979323846));
        } else if (m.find("cospi.") == 0) {
            res = nir_fcos(&b, nir_fmul_imm(&b, arg(0), 3.14159265358979323846));
        } else if (m.find("tanpi.") == 0) {
            nir_def *x = nir_fmul_imm(&b, arg(0), 3.14159265358979323846);
            res = nir_fdiv(&b, nir_fsin(&b, x), nir_fcos(&b, x));
        } else if (m.find("sin.") == 0) {
            res = nir_fsin(&b, arg(0));
        } else if (m.find("cos.") == 0) {
            res = nir_fcos(&b, arg(0));
        } else if (m.find("tan.") == 0) {
            nir_def *x = arg(0);
            res = nir_fdiv(&b, nir_fsin(&b, x), nir_fcos(&b, x));
        } else if (m.find("atan2.") == 0 || m.find("atan.") == 0 || m.find("asin.") == 0 || m.find("acos.") == 0) {
            auto build_atan1 = [&](nir_def *x) -> nir_def * {
                const unsigned bs = x->bit_size;
                nir_def *t = nir_fabs(&b, x);
                nir_def *one = nir_imm_floatN_t(&b, 1.0, bs);
                nir_def *gt1 = nir_flt(&b, one, t);
                nir_def *z = nir_bcsel(&b, gt1, nir_frcp(&b, t), t);
                nir_def *z2 = nir_fmul(&b, z, z);
                nir_def *p = nir_imm_floatN_t(&b, -0.004054058, bs);
                p = nir_ffma(&b, p, z2, nir_imm_floatN_t(&b, 0.0218612288, bs));
                p = nir_ffma(&b, p, z2, nir_imm_floatN_t(&b, -0.0559098861, bs));
                p = nir_ffma(&b, p, z2, nir_imm_floatN_t(&b, 0.0964200441, bs));
                p = nir_ffma(&b, p, z2, nir_imm_floatN_t(&b, -0.1390853351, bs));
                p = nir_ffma(&b, p, z2, nir_imm_floatN_t(&b, 0.1994653599, bs));
                p = nir_ffma(&b, p, z2, nir_imm_floatN_t(&b, -0.3332985605, bs));
                p = nir_ffma(&b, nir_fmul(&b, p, z2), z, z);
                nir_def *r = nir_bcsel(&b, gt1, nir_fsub(&b, nir_imm_floatN_t(&b, 1.5707963267948966, bs), p), p);
                return nir_bcsel(&b, nir_flt_imm(&b, x, 0.0), nir_fneg(&b, r), r);
            };
            auto build_atan2 = [&](nir_def *y, nir_def *x) -> nir_def * {
                const unsigned bs = y->bit_size;
                nir_def *pi = nir_imm_floatN_t(&b, 3.1415926535897932, bs);
                nir_def *half_pi = nir_imm_floatN_t(&b, 1.5707963267948966, bs);
                nir_def *zero = nir_imm_floatN_t(&b, 0.0, bs);
                nir_def *x_zero = nir_feq(&b, x, zero);
                nir_def *safe_x = nir_bcsel(&b, x_zero, nir_imm_floatN_t(&b, 1.0, bs), x);
                nir_def *a = build_atan1(nir_fdiv(&b, y, safe_x));
                nir_def *x_neg = nir_flt(&b, x, zero);
                nir_def *y_neg = nir_flt(&b, y, zero);
                nir_def *adj = nir_bcsel(&b, y_neg, nir_fsub(&b, a, pi), nir_fadd(&b, a, pi));
                nir_def *nz = nir_bcsel(&b, x_neg, adj, a);
                nir_def *z_res =
                    nir_bcsel(&b, nir_flt(&b, zero, y), half_pi, nir_bcsel(&b, y_neg, nir_fneg(&b, half_pi), zero));
                return nir_bcsel(&b, x_zero, z_res, nz);
            };
            if (m.find("atan2.") == 0) {
                res = build_atan2(arg(0), arg(1));
            } else if (m.find("atan.") == 0) {
                res = build_atan1(arg(0));
            } else if (m.find("asin.") == 0) {
                nir_def *x = arg(0);
                nir_def *one = nir_imm_floatN_t(&b, 1.0, x->bit_size);
                nir_def *zero = nir_imm_floatN_t(&b, 0.0, x->bit_size);
                nir_def *c = nir_fsqrt(&b, nir_fmax(&b, nir_fsub(&b, one, nir_fmul(&b, x, x)), zero));
                res = build_atan2(x, c);
            } else {
                nir_def *x = arg(0);
                nir_def *one = nir_imm_floatN_t(&b, 1.0, x->bit_size);
                nir_def *zero = nir_imm_floatN_t(&b, 0.0, x->bit_size);
                nir_def *s = nir_fsqrt(&b, nir_fmax(&b, nir_fsub(&b, one, nir_fmul(&b, x, x)), zero));
                res = build_atan2(s, x);
            }
        } else if (m.find("asinh.") == 0) {
            nir_def *x = arg(0);
            nir_def *ax = nir_fabs(&b, x);
            nir_def *one = nir_imm_floatN_t(&b, 1.0, x->bit_size);
            nir_def *ln = nir_fmul_imm(
                &b, nir_flog2(&b, nir_fadd(&b, ax, nir_fsqrt(&b, nir_ffma(&b, ax, ax, one)))), 0.6931471805599453);
            res = nir_bcsel(&b, nir_flt_imm(&b, x, 0.0), nir_fneg(&b, ln), ln);
        } else if (m.find("acosh.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            nir_def *one = nir_imm_floatN_t(&b, 1.0, x->bit_size);
            nir_def *zero = nir_imm_floatN_t(&b, 0.0, x->bit_size);
            nir_def *sq = nir_fsqrt(&b, nir_fmax(&b, nir_fsub(&b, nir_fmul(&b, x, x), one), zero));
            res = nir_fmul_imm(&b, nir_flog2(&b, nir_fadd(&b, x, sq)), 0.6931471805599453);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("atanh.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            nir_def *one = nir_imm_floatN_t(&b, 1.0, x->bit_size);
            res = nir_fmul_imm(
                &b, nir_flog2(&b, nir_fdiv(&b, nir_fadd(&b, one, x), nir_fsub(&b, one, x))), 0.34657359027997264);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("tanh.") == 0) {
            // Compute FP16 hyperbolic functions in FP32 so intermediate exp2 does not overflow to Inf/Inf=NaN.
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *xf = f16 ? nir_f2f32(&b, orig) : orig;
            nir_def *x =
                nir_fclamp(&b, xf, nir_imm_floatN_t(&b, -10.0, xf->bit_size), nir_imm_floatN_t(&b, 10.0, xf->bit_size));
            nir_def *e2x = nir_fexp2(&b, nir_fmul_imm(&b, x, 2.8853900817779268));
            nir_def *one = nir_imm_floatN_t(&b, 1.0, x->bit_size);
            res = nir_fdiv(&b, nir_fsub(&b, e2x, one), nir_fadd(&b, e2x, one));
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("sinh.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            nir_def *ep = nir_fexp2(&b, nir_fmul_imm(&b, x, 1.4426950408889634));
            nir_def *em = nir_fexp2(&b, nir_fmul_imm(&b, nir_fneg(&b, x), 1.4426950408889634));
            res = nir_fmul_imm(&b, nir_fsub(&b, ep, em), 0.5);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("cosh.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            nir_def *ep = nir_fexp2(&b, nir_fmul_imm(&b, x, 1.4426950408889634));
            nir_def *em = nir_fexp2(&b, nir_fmul_imm(&b, nir_fneg(&b, x), 1.4426950408889634));
            res = nir_fmul_imm(&b, nir_fadd(&b, ep, em), 0.5);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("fmod.") == 0) {
            nir_def *x = arg(0), *y = arg(1);
            res = nir_fsub(&b, x, nir_fmul(&b, y, nir_ftrunc(&b, nir_fdiv(&b, x, y))));
        } else if (m.find("copysign.") == 0) {
            nir_def *x = arg(0), *y = arg(1);
            const unsigned bs = x->bit_size;
            const uint64_t sign_bit = (bs == 16) ? 0x8000ULL : ((bs == 64) ? (1ULL << 63) : 0x80000000ULL);
            res = nir_ior(&b,
                          nir_iand(&b, x, nir_imm_intN_t(&b, static_cast<int64_t>(~sign_bit), bs)),
                          nir_iand(&b, y, nir_imm_intN_t(&b, static_cast<int64_t>(sign_bit), bs)));
        } else if (m.find("ldexp.") == 0) {
            nir_def *x = arg(0);
            nir_def *e = nir_i2fN(&b, arg(1), x->bit_size);
            res = nir_fmul(&b, x, nir_fexp2(&b, e));
        } else if (m.find("mulhi.") == 0 || m.find("mul_hi.") == 0) {
            res = (m.find(".s.") != std::string::npos) ? nir_imul_high(&b, arg(0), arg(1))
                                                       : nir_umul_high(&b, arg(0), arg(1));
        } else if (m.find("mul24.") == 0) {
            res = nir_imul(&b, arg(0), arg(1));
        } else if (m.find("mad24.") == 0) {
            res = nir_iadd(&b, nir_imul(&b, arg(0), arg(1)), arg(2));
        } else if (m.find("addsat.") == 0 || m.find("uadd.sat.") == 0 || m.find("sadd.sat.") == 0) {
            res = (m.find(".s.") != std::string::npos || m.find("sadd.") == 0) ? nir_iadd_sat(&b, arg(0), arg(1))
                                                                               : nir_uadd_sat(&b, arg(0), arg(1));
        } else if (m.find("subsat.") == 0 || m.find("usub.sat.") == 0 || m.find("ssub.sat.") == 0) {
            res = (m.find(".s.") != std::string::npos || m.find("ssub.") == 0) ? nir_isub_sat(&b, arg(0), arg(1))
                                                                               : nir_usub_sat(&b, arg(0), arg(1));
        } else if (m.find("fshl.") == 0) {
            nir_def *hi = arg(0), *lo = arg(1);
            const unsigned bs = hi->bit_size;
            nir_def *sh = nir_iand_imm(&b, coerce_bits(&b, arg(2), 32u, false), static_cast<int64_t>(bs - 1u));
            nir_def *inv = nir_isub(&b, nir_imm_int(&b, static_cast<int>(bs)), sh);
            res = nir_bcsel(&b, nir_ieq_imm(&b, sh, 0), hi, nir_ior(&b, nir_ishl(&b, hi, sh), nir_ushr(&b, lo, inv)));
        } else if (m.find("fshr.") == 0) {
            nir_def *hi = arg(0), *lo = arg(1);
            const unsigned bs = lo->bit_size;
            nir_def *sh = nir_iand_imm(&b, coerce_bits(&b, arg(2), 32u, false), static_cast<int64_t>(bs - 1u));
            nir_def *inv = nir_isub(&b, nir_imm_int(&b, static_cast<int>(bs)), sh);
            res = nir_bcsel(&b, nir_ieq_imm(&b, sh, 0), lo, nir_ior(&b, nir_ushr(&b, lo, sh), nir_ishl(&b, hi, inv)));
        } else if (m.find("rotate.") == 0) {
            nir_def *v = arg(0);
            const unsigned bs = v->bit_size;
            nir_def *sh = nir_iand_imm(&b, coerce_bits(&b, arg(1), 32u, false), static_cast<int64_t>(bs - 1u));
            nir_def *inv = nir_isub(&b, nir_imm_int(&b, static_cast<int>(bs)), sh);
            res = nir_bcsel(&b, nir_ieq_imm(&b, sh, 0), v, nir_ior(&b, nir_ishl(&b, v, sh), nir_ushr(&b, v, inv)));
        } else if (m.find("exp2.") == 0) {
            res = nir_fexp2(&b, arg(0));
        } else if (m.find("exp10.") == 0) {
            res = nir_fexp2(&b, nir_fmul_imm(&b, arg(0), 3.3219280948873623));
        } else if (m.find("exp.") == 0) {
            res = nir_fexp2(&b, nir_fmul_imm(&b, arg(0), 1.4426950408889634));
        } else if (m.find("log2.") == 0) {
            res = nir_flog2(&b, arg(0));
        } else if (m.find("log10.") == 0) {
            res = nir_fmul_imm(&b, nir_flog2(&b, arg(0)), 0.3010299956639812);
        } else if (m.find("log.") == 0) {
            res = nir_fmul_imm(&b, nir_flog2(&b, arg(0)), 0.6931471805599453);
        } else if (m.find("pow.") == 0 || m.find("powr.") == 0) {
            res = nir_fpow(&b, arg(0), arg(1));
        } else if (m.find("sign.") == 0) {
            res = nir_fsign(&b, arg(0));
        } else if (m.find("mix.") == 0) {
            res = nir_flrp(&b, arg(0), arg(1), arg(2));
        } else if (m.find("clz.") == 0 || m.find("ctlz.") == 0) {
            res = nir_clz_u(&b, arg(0));
        } else if (m.find("ctz.") == 0 || m.find("cttz.") == 0) {
            nir_def *x = arg(0);
            nir_def *lsb = nir_find_lsb(&b, x);
            res = nir_bcsel(&b, nir_ieq_imm(&b, x, 0), nir_imm_intN_t(&b, static_cast<int64_t>(x->bit_size), 32), lsb);
            res = coerce_bits(&b, res, scalar_bit_size(mod, inst.type_id), false);
        } else if (m.find("popcount.") == 0 || m.find("ctpop.") == 0) {
            res = coerce_bits(&b, nir_bit_count(&b, arg(0)), scalar_bit_size(mod, inst.type_id), false);
        } else if (m.find("reverse_bits.") == 0 || m.find("bitreverse.") == 0) {
            res = nir_bitfield_reverse(&b, arg(0));
        } else if (m.find("dot.") == 0) {
            res = nir_fdot(&b, arg(0), arg(1));
        } else if (m.find("length.") == 0) {
            nir_def *v = arg(0);
            res = nir_fsqrt(&b, nir_fdot(&b, v, v));
        } else if (m.find("normalize.") == 0) {
            nir_def *v = arg(0);
            res = nir_fmul(&b, v, nir_frsq(&b, nir_fdot(&b, v, v)));
        } else if (m.find("any.") == 0 || m == "any") {
            nir_def *v = coerce_bits(&b, arg(0), 1, false);
            nir_def *acc = nir_channel(&b, v, 0);
            for (unsigned c = 1; c < v->num_components; ++c) {
                acc = nir_ior(&b, acc, nir_channel(&b, v, c));
            }
            res = acc;
        } else if (m.find("all.") == 0 || m == "all") {
            nir_def *v = coerce_bits(&b, arg(0), 1, false);
            nir_def *acc = nir_channel(&b, v, 0);
            for (unsigned c = 1; c < v->num_components; ++c) {
                acc = nir_iand(&b, acc, nir_channel(&b, v, c));
            }
            res = acc;
        }

        b.fp_math_ctrl = saved_fp;

        if (inst.result_val != kInvalidId) {
            if (!res) {
                res = make_zero_def(&b, mod, inst.type_id);
            } else if (is_bfloat_type(inst.type_id) && res->bit_size == 32u) {
                res = f32_to_bf16(res);
            }
            bind_val(inst.result_val, res);
        }
    }
}

}
