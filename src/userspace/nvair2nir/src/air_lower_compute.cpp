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
    local_var_last_def.clear();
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
        sub.const_global_force_rodata = const_global_force_rodata;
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
                auto rhait = root_handle_array_ptrs.find(op_vid);
                if (rhait != root_handle_array_ptrs.end()) {
                    sub.root_handle_array_ptrs[param_vid] = rhait->second;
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
    if (sub.fatal_status != NVAIR_OK)
        fatal_status = sub.fatal_status;
    b.cursor = sub.b.cursor;
    scratch_cursor = sub.scratch_cursor;
    if (same_module) {
        shared_global_offsets = std::move(sub.shared_global_offsets);
        const_global_temp_vars = std::move(sub.const_global_temp_vars);
        const_global_rodata_offsets = std::move(sub.const_global_rodata_offsets);
        const_global_force_rodata = std::move(sub.const_global_force_rodata);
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
                    (unit.name.empty() || f.name == unit.name || f.name == base ||
                     (!unit.entry_name.empty() && f.name == unit.entry_name))) {
                    picked = &f;
                    break;
                }
            }
            if (!picked) {
                for (const auto &f : unit.mod.functions) {
                    if (f.name.rfind("air.", 0) == 0 || f.name.rfind("llvm.", 0) == 0) {
                        continue;
                    }
                    if (callee_matches_indirect_call(inst, unit.mod, f)) {
                        picked = &f;
                        break;
                    }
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
    if (cands.empty())
        return false;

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
                        (f.name == unit.name || f.name == base_name || f.name == cname ||
                         (!unit.entry_name.empty() && f.name == unit.entry_name))) {
                        callee = &f;
                        callee_mod = &unit.mod;
                        callee_opts = &unit.opts;
                        break;
                    }
                }
                if (!callee) {
                    // Specialized functions (MTLFunctionDescriptor.specializedName) rename the
                    // linked call symbol (e.g. "custom_fn") while standalone AIR bitcode retains
                    // the original definition name; match by signature or sole defined non-builtin.
                    const AirFunction *sole_defined = nullptr;
                    uint32_t defined_count = 0u;
                    for (const auto &f : unit.mod.functions) {
                        if (f.is_declaration || f.blocks.empty() ||
                            f.name.rfind("air.", 0) == 0 || f.name.rfind("llvm.", 0) == 0) {
                            continue;
                        }
                        if (callee_matches_indirect_call(inst, unit.mod, f)) {
                            callee = &f;
                            callee_mod = &unit.mod;
                            callee_opts = &unit.opts;
                            break;
                        }
                        sole_defined = &f;
                        ++defined_count;
                    }
                    if (!callee && defined_count == 1u && sole_defined) {
                        callee = sole_defined;
                        callee_mod = &unit.mod;
                        callee_opts = &unit.opts;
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
    err = "unsupported simdgroup matrix operation: " + cname;
    fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
}

void AirToNirConverter::lower_memory_call(const AirInst &inst, bool fill, bool move) {
    const auto &args = inst.operands;
    const AirValue *length = args.size() >= 4 ? get_value(mod, &fn, args[3]) : nullptr;
    if (!length) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "missing memory operation length";
        return;
    }
    const bool fixed = length->kind == ValueKind::ConstInt;
    if (length->kind == ValueKind::ConstNull || (fixed && !length->int_val))
        return;
    const AirValue *vol = args.size() >= 5 ? get_value(mod, &fn, args.back()) : nullptr;
    if (!vol || (vol->kind != ValueKind::ConstNull && (vol->kind != ValueKind::ConstInt || vol->int_val))) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "unsupported volatile memory operation";
        return;
    }

    const uint32_t dst = get_ptr_space(args[1]);
    const uint32_t src = fill ? kAddrSpacePrivate : get_ptr_space(args[2]);
    if (!fill && fixed) {
        auto src_rhait = root_handle_array_ptrs.find(args[2]);
        if (src_rhait != root_handle_array_ptrs.end()) {
            const uint64_t len = length->int_val;
            const AirValue *legacy = args.size() >= 6 ? get_value(mod, &fn, args[4]) : nullptr;
            const uint32_t legacy_align = legacy && legacy->kind == ValueKind::ConstInt
                                              ? static_cast<uint32_t>(std::min<uint64_t>(legacy->int_val, 16u))
                                              : 0u;
            const uint32_t known_dst_align = std::max(
                {legacy_align, mod.get_param_attr(inst.param_attr_id, 1).align, get_known_ptr_align(args[1])});
            const uint32_t dst_align = normalize_align_mul(std::min(known_dst_align, get_ptr_max_align(args[1])), 8u);
            auto emit_dst_store = [&](nir_def *val, nir_def *addr, uint32_t al) {
                if (dst == kAddrSpaceObjectPayload) {
                    emit_store_task_payload(&b, val, addr, al);
                } else if (dst == kAddrSpaceThreadgroup) {
                    emit_store_shared(&b, val, addr, al);
                } else if (dst == kAddrSpacePrivate) {
                    emit_store_scratch(&b, val, addr, al);
                } else {
                    emit_store_global(&b, val, addr, al);
                }
            };
            nir_def *to = coerce_bits(&b, get_val(args[1]), is_32bit_addrspace(dst) ? 32u : 64u, false);
            nir_def *src_off32 = coerce_bits(&b, get_val(args[2]), 32u, false);
            for (uint64_t off = 0; off < len; off += 8ULL) {
                const uint64_t rem = len - off;
                const uint32_t entry_bytes = static_cast<uint32_t>(std::min<uint64_t>(rem, 8ULL));
                nir_def *saddr = nir_iadd_imm(&b, src_off32, static_cast<int64_t>(off));
                nir_def *h32 = emit_load_root_handle_array(src_rhait->second, saddr, 1u, 32u);
                if (entry_bytes == 8u && dst_align >= 8u) {
                    emit_dst_store(nir_u2u64(&b, h32), nir_iadd_imm(&b, to, static_cast<int64_t>(off)), 8u);
                    continue;
                }
                nir_def *h64 = nir_u2u64(&b, h32);
                uint32_t sub = 0u;
                while (sub < entry_bytes) {
                    uint32_t w = std::min<uint32_t>(dst_align, 4u);
                    while (w > entry_bytes - sub || (sub & (w - 1u)) != 0u) {
                        w >>= 1u;
                    }
                    nir_def *shifted = (sub > 0u) ? nir_ushr_imm(&b, h64, sub * 8u) : h64;
                    nir_def *chunk = nir_u2uN(&b, shifted, w * 8u);
                    emit_dst_store(chunk, nir_iadd_imm(&b, to, static_cast<int64_t>(off + sub)), w);
                    sub += w;
                }
            }
            return;
        }
    }
    ConstGlobalPtr cg;
    const bool constant = !fill && resolve_const_global_ptr(args[2], cg);
    const bool unroll = fixed && length->int_val <= 4096u && !move;
    const bool reorder = unroll && !fill && (src == kAddrSpaceConstant || readonly_ptrs.count(args[2]));
    nir_def *to = coerce_bits(&b, get_val(args[1]), is_32bit_addrspace(dst) ? 32u : 64u, false);
    nir_def *from = nullptr;
    nir_def *byte = nullptr;
    nir_variable *lut = nullptr;
    const uint8_t *immediate = nullptr;
    if (fill) {
        byte = coerce_bits(&b, get_val(args[2]), 8u, false);
    } else if (constant && cg.is_static && unroll) {
        const auto &bytes = const_global_bytes[cg.root_gid];
        if (cg.static_byte_off > bytes.size() || length->int_val > bytes.size() - cg.static_byte_off) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "constant copy exceeds initializer";
            return;
        }
        immediate = bytes.data() + cg.static_byte_off;
    } else if (constant) {
        from = const_global_address(args[2], cg, lut);
    } else {
        from = coerce_bits(&b, get_val(args[2]), is_32bit_addrspace(src) ? 32u : 64u, false);
    }

    auto transfer = [&](nir_def *index, uint32_t width) {
        const unsigned comps = std::max(1u, width / 4u);
        const unsigned bits = std::min(32u, width * 8u);
        nir_def *value = nullptr;
        if (fill) {
            nir_def *word = byte;
            if (bits > 8u)
                word = nir_imul_imm(&b, nir_u2uN(&b, byte, bits), bits == 16u ? 0x101u : 0x1010101u);
            value = comps == 1u ? word : nir_replicate(&b, word, comps);
        } else if (immediate) {
            value = bytes_to_nir_imm(immediate, width, comps, bits);
            immediate += width;
        } else {
            nir_def *addr = nir_iadd(&b, from, coerce_bits(&b, index, from->bit_size, false));
            if (lut)
                value = load_from_const_temp_var(lut, addr, comps, bits, width);
            else if (constant)
                value = emit_load_global(&b, comps, bits, addr, width, true);
            else if (src == kAddrSpaceObjectPayload)
                value = emit_load_task_payload(&b, comps, bits, addr, width);
            else if (src == kAddrSpaceThreadgroup)
                value = emit_load_shared(&b, comps, bits, addr, width);
            else if (src == kAddrSpacePrivate)
                value = emit_load_scratch(&b, comps, bits, addr, width);
            else
                value = emit_load_global(&b, comps, bits, addr, width, reorder);
        }
        nir_def *addr = nir_iadd(&b, to, coerce_bits(&b, index, to->bit_size, false));
        if (dst == kAddrSpaceObjectPayload)
            emit_store_task_payload(&b, value, addr, width);
        else if (dst == kAddrSpaceThreadgroup)
            emit_store_shared(&b, value, addr, width);
        else if (dst == kAddrSpacePrivate)
            emit_store_scratch(&b, value, addr, width);
        else
            emit_store_global(&b, value, addr, width);
    };

    if (unroll) {
        const AirValue *legacy = args.size() >= 6 ? get_value(mod, &fn, args[4]) : nullptr;
        uint32_t align = legacy && legacy->kind == ValueKind::ConstInt
                             ? static_cast<uint32_t>(std::min<uint64_t>(legacy->int_val, 16u))
                             : 0u;
        auto alignment = [&](unsigned i) {
            const uint32_t known =
                std::max({align, mod.get_param_attr(inst.param_attr_id, i).align, get_known_ptr_align(args[i])});
            return normalize_align_mul(std::min(known, get_ptr_max_align(args[i])), 8u);
        };
        uint32_t width = fill ? alignment(1) : std::min(alignment(1), alignment(2));
        for (uint32_t offset = 0; offset < length->int_val; offset += width) {
            while (width > length->int_val - offset)
                width >>= 1;
            transfer(nir_imm_int(&b, offset), width);
        }
        return;
    }

    nir_def *size = get_val(args[3]);
    if (size->num_components != 1u || (size->bit_size != 32u && size->bit_size != 64u)) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "unsupported memory operation length";
        return;
    }
    auto markDynamic = [&](uint32_t vid) {
        const auto it = scratch_ptr_mask.find(vid);
        if (it != scratch_ptr_mask.end() && it->second)
            mark_scratch_regions_dynamic(it->second);
        else
            mark_scratch_untracked();
    };
    if (dst == kAddrSpacePrivate)
        markDynamic(args[1]);
    if (!fill && !constant && src == kAddrSpacePrivate)
        markDynamic(args[2]);

    // When the destination starts above the source, memmove must consume the high bytes first.
    nir_def *reverse = move && !constant && src == dst ? nir_ult(&b, from, to) : nullptr;
    nir_variable *cursor = nir_local_variable_create(b.impl, glsl_uintN_t_type(size->bit_size), nullptr);
    nir_store_var(&b, cursor, nir_imm_intN_t(&b, 0, size->bit_size), 1u);
    nir_push_loop(&b);
    nir_def *i = nir_load_var(&b, cursor);
    nir_break_if(&b, nir_uge(&b, i, size));
    nir_def *next = nir_iadd_imm(&b, i, 1);
    transfer(reverse ? nir_bcsel(&b, reverse, nir_isub(&b, size, next), i) : i, 1u);
    nir_store_var(&b, cursor, next, 1u);
    nir_pop_loop(&b, nullptr);
}

nir_def *AirToNirConverter::dispatch_size() {
    if (ep.stage == NVAIR_STAGE_COMPUTE && opts && opts->nonuniform_dispatch) {
        return emit_ldc(&b, 3, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_DISPATCH_TG_OFFSET), 4);
    }
    return nir_load_workgroup_size(&b);
}

nir_def *AirToNirConverter::group_position() {
    nir_def *group = nir_load_workgroup_id(&b);
    if (ep.stage == NVAIR_STAGE_COMPUTE && opts && opts->nonuniform_dispatch) {
        nir_def *origin = emit_ldc(&b, 3, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_GROUP_ORIGIN_OFFSET), 4);
        group = nir_iadd(&b, group, origin);
    }
    return group;
}

nir_def *AirToNirConverter::global_position() {
    // A short edge group starts at the nominal stride but local indices use its physical size.
    if (ep.stage == NVAIR_STAGE_COMPUTE && opts && opts->nonuniform_dispatch) {
        return nir_iadd(&b, nir_imul(&b, group_position(), dispatch_size()), nir_load_local_invocation_id(&b));
    }
    return nir_load_global_invocation_id(&b, 32);
}

static nir_def *opencl_buffer(nir_builder *b, unsigned slot) {
    return emit_ldc(b, 1, 64, NV_ROOT_CBUF_INDEX, nir_imm_int(b, NV_ROOT_CBUF_BUFFERS_OFFSET + slot * 8u), 8);
}

nir_def *AirToNirConverter::opencl_channel(uint32_t handle, bool order) {
    auto it = handle_tex_slot.find(handle);
    if (it == handle_tex_slot.end() || it->second >= NV_ROOT_CBUF_MAX_TEXTURES) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "OpenCL image argument has no texture slot";
        return nir_imm_int(&b, 0);
    }
    // Image info is allocated only when the pipeline marks buffer 2 active.
    if (refl.num_bindings == 0 ||
        refl.bindings[refl.num_bindings - 1].kind != NVAIR_BINDING_BUFFER ||
        refl.bindings[refl.num_bindings - 1].slot != NVAIR_CL_IMAGES_SLOT) {
        if (refl.num_bindings >= NVAIR_MAX_BINDINGS) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "OpenCL image table exceeds the binding limit";
            return nir_imm_int(&b, 0);
        }
        NVAirBinding &images = refl.bindings[refl.num_bindings++];
        images.kind = NVAIR_BINDING_BUFFER;
        images.access = NVAIR_ACCESS_READ;
        images.slot = NVAIR_CL_IMAGES_SLOT;
        images.array_size = 1;
        images.address_space = kAddrSpaceConstant;
        images.elem_size = 8;
        images.alignment = 4;
        images.arg_index = kInvalidId;
        std::snprintf(images.name, sizeof(images.name), "images");
    }
    nir_def *base = opencl_buffer(&b, NVAIR_CL_IMAGES_SLOT);
    return emit_load_global(&b, 1, 32, nir_iadd_imm(&b, base, it->second * 8 + (order ? 4 : 0)), 4, true);
}

static nir_rounding_mode opencl_rounding(const std::string &name) {
    if (name.find(".rte") != std::string::npos)
        return nir_rounding_mode_rtne;
    if (name.find(".rtz") != std::string::npos)
        return nir_rounding_mode_rtz;
    if (name.find(".rtp") != std::string::npos)
        return nir_rounding_mode_ru;
    if (name.find(".rtn") != std::string::npos)
        return nir_rounding_mode_rd;
    return nir_rounding_mode_undef;
}

bool AirToNirConverter::lower_opencl_call(const AirInst &inst, const std::string &name) {
    auto invalid = [&]() {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Invalid OpenCL intrinsic: " + name;
        if (inst.result_val != kInvalidId) {
            bind_val(inst.result_val, make_zero_def(&b, mod, inst.type_id));
        }
        return true;
    };
    if (name.find("air.abs_diff.") == 0) {
        if (inst.operands.size() != 3u || inst.type_id >= mod.types.size()) {
            return invalid();
        }
        const auto &type = mod.types[inst.type_id];
        const bool vector = type.kind == TypeKind::Vector;
        const uint32_t elem = vector ? type.elem_type : inst.type_id;
        if (elem >= mod.types.size() || mod.types[elem].kind != TypeKind::Integer) {
            return invalid();
        }
        const unsigned bits = mod.types[elem].bit_width;
        const uint64_t lanes = vector ? type.num_elems : 1u;
        if ((bits != 8 && bits != 16 && bits != 32 && bits != 64) ||
            (vector && lanes != 2 && lanes != 3 && lanes != 4 && lanes != 8 && lanes != 16)) {
            return invalid();
        }
        std::string suffix = "i" + std::to_string(bits);
        if (vector) {
            suffix = "v" + std::to_string(lanes) + suffix;
        }
        const bool is_signed = name == "air.abs_diff.s." + suffix;
        if (!is_signed && name != "air.abs_diff.u." + suffix) {
            return invalid();
        }
        const AirValue *lhs = get_value(mod, &fn, inst.operands[1]);
        const AirValue *rhs = get_value(mod, &fn, inst.operands[2]);
        if (!lhs || !rhs || lhs->type_id != inst.type_id || rhs->type_id != inst.type_id) {
            return invalid();
        }
        nir_def *x = get_val(inst.operands[1]);
        nir_def *y = get_val(inst.operands[2]);
        if (x->num_components != lanes || y->num_components != lanes || x->bit_size != bits || y->bit_size != bits) {
            return invalid();
        }
        bind_val(inst.result_val, is_signed ? nir_iabs_diff(&b, x, y) : nir_uabs_diff(&b, x, y));
        return true;
    }
    bool load_half = name.find("air.vload_half.") == 0 || name.find("air.vloada_half.") == 0;
    bool store_half = name.find("air.vstore_half.") == 0 || name.find("air.vstorea_half.") == 0;
    if (load_half || store_half) {
        if (inst.operands.size() != (load_half ? 3u : 4u)) {
            return invalid();
        }
        const uint32_t ptr = inst.operands.back();
        const uint32_t space = get_ptr_space(ptr);
        const bool shared = space == kAddrSpaceThreadgroup;
        if ((!shared && space != kAddrSpaceDevice && !(load_half && space == kAddrSpaceConstant)) ||
            hw_cbuf_ptrs.count(ptr)) {
            return invalid();
        }
        nir_def *value = load_half ? nullptr : get_val(inst.operands[1]);
        const unsigned lanes = load_half ? value_num_components(mod, inst.type_id) : value->num_components;
        const bool aligned = name.find("a_half.") != std::string::npos;
        const unsigned stride = aligned && lanes == 3 ? 4 : lanes;
        const unsigned bits = shared ? 32 : 64;
        nir_def *index = get_val(inst.operands[load_half ? 1 : 2]);
        if (index->num_components != 1 ||
            lanes == 0 ||
            lanes > 16 ||
            (load_half ? scalar_bit_size(mod, inst.type_id) : value->bit_size) != 32) {
            return invalid();
        }
        nir_def *offset = nir_imul_imm(&b, coerce_bits(&b, index, bits, false), 2 * stride);
        nir_def *addr = nir_iadd(&b, coerce_bits(&b, get_val(ptr), bits, false), offset);
        nir_def *channels[16] {};
        const unsigned max_align_b =
            (!shared && opts && opts->max_buffer_align > 0u && opts->max_buffer_align < 16u)
                ? static_cast<unsigned>(opts->max_buffer_align)
                : 16u;
        const bool is_ro_const = (space == kAddrSpaceConstant);
        if (load_half) {
            unsigned i = 0u;
            if (aligned && (lanes == 2u || lanes == 3u || lanes == 4u || lanes == 8u || lanes == 16u)) {
                // OpenCL 1.2 §6.1.7 guarantees vloada_half{2,3,4,8,16} alignment to 2*stride bytes
                // (stride = 4 for lanes == 3, i.e. 8B-aligned, so load 2+1 without over-fetching).
                while (i < lanes) {
                    const unsigned rem = lanes - i;
                    nir_def *at = i ? nir_iadd_imm(&b, addr, i * 2u) : addr;
                    if (rem >= 8u && max_align_b >= 16u && (i & 7u) == 0u) {
                        nir_def *wv = shared ? emit_load_shared(&b, 4u, 32u, at, 16u)
                                             : emit_load_global(&b, 4u, 32u, at, 16u, is_ro_const);
                        for (unsigned c = 0u; c < 4u; ++c) {
                            nir_def *w = nir_channel(&b, wv, c);
                            channels[i + c * 2u] = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, w));
                            channels[i + c * 2u + 1u] = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, w));
                        }
                        i += 8u;
                    } else if (rem >= 4u && max_align_b >= 8u && (i & 3u) == 0u) {
                        nir_def *hv = shared ? emit_load_shared(&b, 4u, 16u, at, 8u)
                                             : emit_load_global(&b, 4u, 16u, at, 8u, is_ro_const);
                        for (unsigned c = 0u; c < 4u; ++c) {
                            channels[i + c] = nir_f2f32(&b, nir_channel(&b, hv, c));
                        }
                        i += 4u;
                    } else if (rem >= 2u && max_align_b >= 4u && (i & 1u) == 0u) {
                        nir_def *hv = shared ? emit_load_shared(&b, 2u, 16u, at, 4u)
                                             : emit_load_global(&b, 2u, 16u, at, 4u, is_ro_const);
                        channels[i] = nir_f2f32(&b, nir_channel(&b, hv, 0u));
                        channels[i + 1u] = nir_f2f32(&b, nir_channel(&b, hv, 1u));
                        i += 2u;
                    } else {
                        break;
                    }
                }
            }
            for (; i < lanes; ++i) {
                nir_def *at = i ? nir_iadd_imm(&b, addr, i * 2u) : addr;
                nir_def *h = shared ? emit_load_shared(&b, 1u, 16u, at, 2u)
                                    : emit_load_global(&b, 1u, 16u, at, 2u, is_ro_const);
                channels[i] = nir_f2f32(&b, h);
            }
            bind_val(inst.result_val, nir_vec(&b, channels, lanes));
        } else {
            nir_rounding_mode mode = opencl_rounding(name);
            const nir_rounding_mode eff_mode = (mode == nir_rounding_mode_undef) ? nir_rounding_mode_rtne : mode;
            for (unsigned i = 0u; i < lanes; ++i) {
                channels[i] = nir_convert_alu_types(&b,
                                                    16u,
                                                    nir_channel(&b, value, i),
                                                    nir_type_float32,
                                                    nir_type_float16,
                                                    eff_mode,
                                                    false,
                                                    nir_fp_no_fast_math);
            }
            unsigned i = 0u;
            if (aligned && (lanes == 2u || lanes == 3u || lanes == 4u || lanes == 8u || lanes == 16u)) {
                while (i < lanes) {
                    const unsigned rem = lanes - i;
                    nir_def *at = i ? nir_iadd_imm(&b, addr, i * 2u) : addr;
                    if (rem >= 8u && max_align_b >= 16u && (i & 7u) == 0u) {
                        nir_def *words[4];
                        for (unsigned c = 0u; c < 4u; ++c) {
                            const unsigned lo_i = i + c * 2u;
                            const unsigned hi_i = lo_i + 1u;
                            if (eff_mode == nir_rounding_mode_rtne || eff_mode == nir_rounding_mode_rtz) {
                                // Emit vec2 f2f16_{rtne,rtz} so NAK lowers to exact f2fp.pack_ab on SM86+
                                // (avoiding pack_half_2x16_split, which nir_opt_algebraic rewrites to RTZ).
                                nir_def *pair = nir_vec2(&b, nir_channel(&b, value, lo_i), nir_channel(&b, value, hi_i));
                                const uint32_t saved_fp = b.fp_math_ctrl;
                                b.fp_math_ctrl = nir_fp_no_fast_math;
                                nir_def *h2 = (eff_mode == nir_rounding_mode_rtne) ? nir_f2f16_rtne(&b, pair)
                                                                                   : nir_f2f16_rtz(&b, pair);
                                b.fp_math_ctrl = saved_fp;
                                words[c] = nir_pack_32_2x16(&b, h2);
                            } else {
                                words[c] = nir_pack_32_2x16_split(&b, channels[lo_i], channels[hi_i]);
                            }
                        }
                        nir_def *wv = nir_vec(&b, words, 4u);
                        if (shared)
                            emit_store_shared(&b, wv, at, 16u);
                        else
                            emit_store_global(&b, wv, at, 16u);
                        i += 8u;
                    } else if (rem >= 4u && max_align_b >= 8u && (i & 3u) == 0u) {
                        nir_def *hv = nir_vec(&b, &channels[i], 4u);
                        if (shared)
                            emit_store_shared(&b, hv, at, 8u);
                        else
                            emit_store_global(&b, hv, at, 8u);
                        i += 4u;
                    } else if (rem >= 2u && max_align_b >= 4u && (i & 1u) == 0u) {
                        nir_def *hv = nir_vec(&b, &channels[i], 2u);
                        if (shared)
                            emit_store_shared(&b, hv, at, 4u);
                        else
                            emit_store_global(&b, hv, at, 4u);
                        i += 2u;
                    } else {
                        break;
                    }
                }
            }
            for (; i < lanes; ++i) {
                nir_def *at = i ? nir_iadd_imm(&b, addr, i * 2u) : addr;
                if (shared)
                    emit_store_shared(&b, channels[i], at, 2u);
                else
                    emit_store_global(&b, channels[i], at, 2u);
            }
        }
        return true;
    }
    const bool order = name.find("air.get_channel_order_texture_") == 0;
    if (order || name.find("air.get_channel_data_type_texture_") == 0) {
        if (inst.operands.size() != 2) {
            return invalid();
        }
        bind_val(inst.result_val, opencl_channel(inst.operands[1], order));
        return true;
    }
    if (name.find("air.get_") != 0) {
        return false;
    }
    const bool work_dim = name == "air.get_work_dim.i32";
    const bool offset = name == "air.get_global_offset.i32";
    const bool global = name == "air.get_global_id.i32";
    const bool size = name == "air.get_global_size.i32";
    const bool groups = name == "air.get_num_groups.i32";
    const bool local_size = name == "air.get_local_size.i32";
    const bool local = name == "air.get_local_id.i32";
    const bool group = name == "air.get_group_id.i32";
    if (!(work_dim || offset || global || size || groups || local_size || local || group)) {
        return false;
    }
    if (inst.operands.size() != (work_dim ? 1u : 2u) ||
        scalar_bit_size(mod, inst.type_id) != 32 ||
        value_num_components(mod, inst.type_id) != 1) {
        return invalid();
    }
    auto load_cl_dispatch_word = [&](unsigned word) -> nir_def * {
        refl.uses_opencl_dispatch = true;
        if (opts && opts->opencl_inline_dispatch) {
            return emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX,
                            nir_imm_int(&b, static_cast<int>(NV_ROOT_CBUF_CL_DISPATCH_OFFSET + 4u * word)), 4);
        }
        nir_def *base = opencl_buffer(&b, NVAIR_CL_DISPATCH_SLOT);
        return emit_load_global(&b, 1, 32, word ? nir_iadd_imm(&b, base, 4u * word) : base, 4, true);
    };
    if (work_dim) {
        bind_val(inst.result_val, load_cl_dispatch_word(3u));
        return true;
    }
    const AirValue *dim_val = get_value(mod, &fn, inst.operands[1]);
    const bool dim_is_const = (dim_val && (dim_val->kind == ValueKind::ConstInt || dim_val->kind == ValueKind::ConstNull));
    const uint64_t const_dim = (dim_val && dim_val->kind == ValueKind::ConstInt) ? dim_val->int_val : 0ull;
    if (dim_is_const) {
        if (const_dim >= 3ull) {
            bind_val(inst.result_val, nir_imm_int(&b, size || local_size || groups ? 1 : 0));
            return true;
        }
        const unsigned d = static_cast<unsigned>(const_dim);
        if (offset || global) {
            nir_def *off_d = load_cl_dispatch_word(d);
            if (global) {
                off_d = nir_iadd(&b, off_d, nir_channel(&b, global_position(), d));
            }
            bind_val(inst.result_val, off_d);
            return true;
        }
        if (size) {
            bind_val(inst.result_val,
                     emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_GRID_THREADS_OFFSET + 4u * d), 4));
            return true;
        }
        nir_def *v = groups ? nir_load_num_workgroups(&b)
                            : (local_size ? nir_load_workgroup_size(&b)
                                          : (local ? nir_load_local_invocation_id(&b) : group_position()));
        bind_val(inst.result_val, nir_channel(&b, v, d));
        return true;
    }
    nir_def *v = nullptr;
    if (offset || global) {
        nir_def *offsets[3];
        for (unsigned i = 0; i < 3; ++i) {
            offsets[i] = load_cl_dispatch_word(i);
        }
        v = nir_vec(&b, offsets, 3);
        if (global) {
            v = nir_iadd(&b, v, global_position());
        }
    } else if (size) {
        v = emit_ldc(&b, 3, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_GRID_THREADS_OFFSET), 4);
    } else if (groups) {
        v = nir_load_num_workgroups(&b);
    } else if (local_size) {
        v = nir_load_workgroup_size(&b);
    } else if (local) {
        v = nir_load_local_invocation_id(&b);
    } else {
        v = group_position();
    }
    nir_def *dim = get_val(inst.operands[1]);
    if (dim->bit_size != 32 || dim->num_components != 1) {
        return invalid();
    }
    nir_def *value = nir_imm_int(&b, size || local_size || groups ? 1 : 0);
    for (unsigned i = 0; i < 3; ++i) {
        value = nir_bcsel(&b, nir_ieq_imm(&b, dim, i), nir_channel(&b, v, i), value);
    }
    bind_val(inst.result_val, value);
    return true;
}

static unsigned barrier_modes(uint64_t flags, bool opencl) {
    unsigned modes = 0;
    if (flags & 1u)
        modes |= opencl ? nir_var_mem_shared : nir_var_mem_global;
    if (flags & 2u)
        modes |= opencl ? nir_var_mem_global : nir_var_mem_shared;
    if (flags & 4u)
        modes |= nir_var_mem_global | nir_var_image;
    if (flags & 8u)
        modes |= nir_var_mem_shared;
    if (flags & 16u)
        modes |= nir_var_mem_task_payload;
    return modes;
}

void AirToNirConverter::lower_call(const AirInst &inst) {
    if (inst.operands.empty()) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "missing call target";
        return;
    }
    const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
    if (!cv || cv->kind != ValueKind::Function) {
        if (!try_lower_indirect_call(inst)) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "unresolved indirect call";
        }
        return;
    }
    const std::string cname = cv->name;
    if (try_inline_module_call(inst, cname)) {
        return;
    }
    if (((opts && opts->opencl_mode) || cname.find("air.abs_diff.") == 0) && lower_opencl_call(inst, cname)) {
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

    // Integer-coordinate texture reads have no hardware sampler operand.
    if (cname == "air.get_read_sampler")
        return;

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

    auto fence_modes = [&]() -> unsigned {
        const bool opencl = opts && opts->opencl_mode;
        const AirValue *flags = inst.operands.size() >= 2 ? get_value(mod, &fn, inst.operands[1]) : nullptr;
        if (flags && (flags->kind == ValueKind::ConstInt || flags->kind == ValueKind::ConstNull)) {
            return barrier_modes(flags->kind == ValueKind::ConstInt ? flags->int_val : 0u, opencl);
        }
        // OpenCL forwards the fence mask through an inlined function parameter.
        if (opencl && flags && flags->kind == ValueKind::Argument) {
            nir_def *mask = arg(0);
            if (mask->num_components == 1 && mask->bit_size == 32 && nir_src_is_const(nir_src_for_ssa(mask))) {
                const uint64_t value = nir_src_as_uint(nir_src_for_ssa(mask));
                if (value >= 1u && value <= 3u) {
                    return barrier_modes(value, true);
                }
            }
        }
        return nir_var_mem_shared | nir_var_mem_global;
    };
    // Barriers: decode Metal mem_flags (operand 1) and thread_scope (operand 2) to avoid spurious L1/GPU flushes.
    if (cname.find("air.wg.barrier") == 0 ||
        cname.find("air.threadgroup_barrier") == 0 ||
        cname.find("air.simdgroup_barrier") == 0 ||
        cname.find("air.simdgroup.barrier") == 0) {
        const bool is_simd = (cname.find("air.simdgroup") == 0);
        // NAK only lowers SCOPE_NONE and SCOPE_WORKGROUP execution barriers.
        const mesa_scope exec_scope = is_simd ? SCOPE_NONE : SCOPE_WORKGROUP;
        mesa_scope mem_scope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
        const unsigned modes = fence_modes();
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
        bool is_def = defined_func_const_globals.count(inst.operands[1]) > 0;
        if (!is_def) {
            ConstGlobalPtr cgp;
            if (resolve_const_global_ptr(inst.operands[1], cgp)) {
                is_def = defined_func_const_globals.count(cgp.root_gid) > 0;
            }
        }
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
    const bool fill = cname.find("llvm.memset.") == 0;
    const bool move = cname.find("llvm.memmove.") == 0;
    if (fill || move || cname.find("llvm.memcpy.") == 0) {
        lower_memory_call(inst, fill, move);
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
        if (opts &&
            opts->opencl_mode &&
            !src_bf16 &&
            !dst_bf16 &&
            dst_bits > 1 &&
            src->bit_size > 1 &&
            (opencl_rounding(cname) != nir_rounding_mode_undef || cname.find(".sat") != std::string::npos)) {
            const bool sat = cname.find(".sat") != std::string::npos;
            const auto src_type = static_cast<nir_alu_type>((src_f   ? nir_type_float
                                                             : src_s ? nir_type_int
                                                                     : nir_type_uint) |
                                                            src->bit_size);
            const auto dst_type = static_cast<nir_alu_type>((dst_f   ? nir_type_float
                                                             : dst_s ? nir_type_int
                                                                     : nir_type_uint) |
                                                            dst_bits);
            if (sat && src_f && !dst_f) {
                const uint32_t saved_fp = b.fp_math_ctrl;
                b.fp_math_ctrl = nir_fp_no_fast_math;
                src = nir_bcsel(&b, nir_fneu(&b, src, src), nir_imm_zero(&b, src->num_components, src->bit_size), src);
                b.fp_math_ctrl = saved_fp;
            }
            res = nir_convert_alu_types(
                &b, dst_bits, src, src_type, dst_type, opencl_rounding(cname), sat, nir_fp_no_fast_math);
            bind_val(inst.result_val, res);
            return;
        }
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
        const unsigned modes = fence_modes();
        mesa_scope mem_scope = SCOPE_DEVICE;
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
        nir_atomic_op aop;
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
        else {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "unsupported atomic: " + cname;
            return;
        }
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

    // Derivatives (Fragment) — NAK ddx/ddy hardware ops require 32-bit float operands.
    // Handle air.dfdx/dfdy/fwidth as well as air.fast_* and air.precise_* variants.
    if (cname.find("air.dfdx") == 0 || cname.find("air.fast_dfdx") == 0 || cname.find("air.precise_dfdx") == 0) {
        nir_def *x = arg(0);
        const unsigned orig_bits = x->bit_size;
        if (orig_bits != 32u) {
            x = nir_f2f32(&b, x);
        }
        nir_def *res = nir_ddx(&b, x);
        if (orig_bits != 32u) {
            res = nir_f2fN(&b, res, orig_bits);
        }
        bind_val(inst.result_val, res);
        return;
    }
    if (cname.find("air.dfdy") == 0 || cname.find("air.fast_dfdy") == 0 || cname.find("air.precise_dfdy") == 0) {
        nir_def *x = arg(0);
        const unsigned orig_bits = x->bit_size;
        if (orig_bits != 32u) {
            x = nir_f2f32(&b, x);
        }
        nir_def *res = nir_ddy(&b, x);
        if (orig_bits != 32u) {
            res = nir_f2fN(&b, res, orig_bits);
        }
        bind_val(inst.result_val, res);
        return;
    }
    if (cname.find("air.fwidth") == 0 || cname.find("air.fast_fwidth") == 0 || cname.find("air.precise_fwidth") == 0) {
        nir_def *x = arg(0);
        const unsigned orig_bits = x->bit_size;
        if (orig_bits != 32u) {
            x = nir_f2f32(&b, x);
        }
        nir_def *res = nir_fadd(&b, nir_fabs(&b, nir_ddx(&b, x)), nir_fabs(&b, nir_ddy(&b, x)));
        if (orig_bits != 32u) {
            res = nir_f2fN(&b, res, orig_bits);
        }
        bind_val(inst.result_val, res);
        return;
    }

    // Math & ALU intrinsics (air.fast_*, air.precise_*, air.*, llvm.*)
    std::string m = cname;
    const bool native = opts && opts->opencl_mode && m.find("air.native_") == 0;
    const bool is_fast_prefix = native || (m.find("air.fast_") == 0);
    const bool is_precise_prefix = (m.find("air.precise_") == 0);
    if (is_fast_prefix)
        m = m.substr(native ? 11 : 9);
    else if (is_precise_prefix)
        m = m.substr(12);
    else if (m.find("air.") == 0)
        m = m.substr(4);
    else if (m.find("llvm.") == 0)
        m = m.substr(5);

    const uint32_t saved_fp = b.fp_math_ctrl;
    const bool is_fast_call = is_fast_prefix || (!is_precise_prefix && ((inst.fast_math & (0x01u | 0x10u)) != 0u));
    const bool is_compute = (nir && nir->info.stage == MESA_SHADER_COMPUTE);
    if (is_precise_prefix) {
        b.fp_math_ctrl = nir_fp_no_fast_math;
    } else if (is_fast_prefix) {
        b.fp_math_ctrl = is_compute ? nir_fp_fast_math : (nir_fp_fast_math | nir_fp_preserve_nan);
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
            // Promote f16 divide through f32: NIR's lower_fdiv=true otherwise lowers 16-bit fdiv
            // back to f16 frcp, where |den| < 1.53e-5 overflows to +INF (0 * +INF = NaN).
            if (num->bit_size == 16u) {
                nir_def *n32 = nir_f2f32(&b, num);
                nir_def *d32 = nir_f2f32(&b, den);
                nir_def *q32 = is_fast_call ? nir_fmul(&b, n32, nir_frcp(&b, d32)) : nir_fdiv(&b, n32, d32);
                res = nir_f2f16(&b, q32);
            } else if (is_fast_call && num->bit_size == 32u) {
                res = nir_fmul(&b, num, nir_frcp(&b, den));
            } else {
                res = nir_fdiv(&b, num, den);
            }
        } else if (m.find("recip.") == 0) {
            nir_def *x = arg(0);
            if (x->bit_size == 16u) {
                nir_def *x32 = nir_f2f32(&b, x);
                nir_def *r32 = is_fast_call ? nir_frcp(&b, x32) : nir_fdiv(&b, nir_imm_float(&b, 1.0f), x32);
                const uint32_t prev_fp = b.fp_math_ctrl;
                b.fp_math_ctrl = nir_fp_no_fast_math;
                res = nir_f2f16(&b, r32);
                b.fp_math_ctrl = prev_fp;
            } else if (is_fast_call && x->bit_size == 32u) {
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
            b.fp_math_ctrl = nir_fp_no_fast_math;
            nir_def *x = arg(0);
            nir_def *whole = nir_ftrunc(&b, x);
            nir_def *fraction = nir_fabs(&b, nir_fsub(&b, x, whole));
            nir_def *increment = nir_fge(&b, fraction, nir_imm_floatN_t(&b, 0.5, x->bit_size));
            res = nir_bcsel(&b, increment, nir_fadd(&b, whole, nir_fsign(&b, x)), whole);
        } else if (m.find("fract.") == 0) {
            res = nir_ffract(&b, arg(0));
        } else if (m.find("rsqrt.") == 0) {
            nir_def *x = arg(0);
            if (x->bit_size == 16u) {
                nir_def *r32 = nir_frsq(&b, nir_f2f32(&b, x));
                const uint32_t prev_fp = b.fp_math_ctrl;
                b.fp_math_ctrl = nir_fp_no_fast_math;
                res = nir_f2f16(&b, r32);
                b.fp_math_ctrl = prev_fp;
            } else {
                res = nir_frsq(&b, x);
            }
        } else if (m.find("sqrt.") == 0) {
            nir_def *x = arg(0);
            res = (x->bit_size == 16u) ? nir_f2f16(&b, nir_fsqrt(&b, nir_f2f32(&b, x))) : nir_fsqrt(&b, x);
        } else if (m.find("sinpi.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = nir_fmul_imm(&b, f16 ? nir_f2f32(&b, orig) : orig, 3.14159265358979323846);
            res = nir_fsin(&b, x);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("cospi.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = nir_fmul_imm(&b, f16 ? nir_f2f32(&b, orig) : orig, 3.14159265358979323846);
            res = nir_fcos(&b, x);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("tanpi.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = nir_fmul_imm(&b, f16 ? nir_f2f32(&b, orig) : orig, 3.14159265358979323846);
            res = nir_fdiv(&b, nir_fsin(&b, x), nir_fcos(&b, x));
            if (f16)
                res = nir_f2f16(&b, res);
        } else if ((m.find("sincos.") == 0 && inst.operands.size() >= 3) || m.find("sin.") == 0 || m.find("cos.") == 0) {
            nir_def *x = arg(0);
            const bool allow_inv_trig_fold =
                (b.shader && b.shader->info.stage == MESA_SHADER_FRAGMENT) || is_fast_call;
            auto try_fold_inv_trig = [&](nir_def *angle) -> std::pair<nir_def *, nir_def *> {
                if (!allow_inv_trig_fold || !angle || angle->bit_size != 32u || angle->num_components != 1u) {
                    return {nullptr, nullptr};
                }
                int k = 1;
                nir_def *cur = angle;
                const InvTrigOrigin *orig = nullptr;
                for (int depth = 0; depth < 10 && cur; ++depth) {
                    auto it = inv_trig_origins.find(cur);
                    if (it != inv_trig_origins.end()) {
                        if (it->second.def_block == nir_cursor_current_block(b.cursor) && k >= -16 && k <= 16 && k != 0) {
                            orig = &it->second;
                        }
                        break;
                    }
                    nir_instr *ci = nir_def_instr(cur);
                    if (!ci) {
                        break;
                    }
                    if (ci->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ci);
                        if (intr->intrinsic == nir_intrinsic_load_deref &&
                            ci->block == nir_cursor_current_block(b.cursor)) {
                            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
                            if (deref && deref->deref_type == nir_deref_type_var && deref->var) {
                                // Resolve the most recent store before this load_deref (not local_var_last_def,
                                // which may reflect a later overwrite in the same block).
                                nir_def *found_def = nullptr;
                                for (nir_instr *pi = nir_instr_prev(ci); pi != nullptr; pi = nir_instr_prev(pi)) {
                                    if (pi->type == nir_instr_type_call) {
                                        break;
                                    }
                                    if (pi->type != nir_instr_type_intrinsic) {
                                        continue;
                                    }
                                    nir_intrinsic_instr *pintr = nir_instr_as_intrinsic(pi);
                                    if (pintr->intrinsic == nir_intrinsic_store_deref) {
                                        nir_deref_instr *sd = nir_src_as_deref(pintr->src[0]);
                                        if (!sd || sd->deref_type != nir_deref_type_var) {
                                            break;
                                        }
                                        if (sd->var == deref->var) {
                                            if (nir_intrinsic_write_mask(pintr) == 1u) {
                                                found_def = pintr->src[1].ssa;
                                            }
                                            break;
                                        }
                                    } else if (pintr->intrinsic == nir_intrinsic_copy_deref ||
                                               pintr->intrinsic == nir_intrinsic_store_scratch) {
                                        break;
                                    }
                                }
                                if (found_def) {
                                    cur = found_def;
                                    continue;
                                }
                            }
                        }
                        break;
                    }
                    if (ci->type != nir_instr_type_alu) {
                        break;
                    }
                    nir_alu_instr *alu = nir_instr_as_alu(ci);
                    if (alu->op == nir_op_fneg) {
                        k = -k;
                        cur = alu->src[0].src.ssa;
                    } else if (alu->op == nir_op_fadd && alu->src[0].src.ssa == alu->src[1].src.ssa) {
                        k *= 2;
                        cur = alu->src[0].src.ssa;
                    } else if (alu->op == nir_op_fmul) {
                        nir_def *s0 = alu->src[0].src.ssa;
                        nir_def *s1 = alu->src[1].src.ssa;
                        auto get_int_f32 = [](nir_def *d, int &v) -> bool {
                            if (!d || d->bit_size != 32u || d->num_components != 1u)
                                return false;
                            nir_instr *di = nir_def_instr(d);
                            if (!di || di->type != nir_instr_type_load_const)
                                return false;
                            float fv = nir_instr_as_load_const(di)->value[0].f32;
                            if (fv >= -16.0f && fv <= 16.0f && fv != 0.0f && std::floor(fv) == fv) {
                                v = static_cast<int>(fv);
                                return true;
                            }
                            return false;
                        };
                        int c = 0;
                        if (get_int_f32(s1, c)) {
                            k *= c;
                            cur = s0;
                        } else if (get_int_f32(s0, c)) {
                            k *= c;
                            cur = s1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if (!orig) {
                    return {nullptr, nullptr};
                }
                const InvTrigScKey key {cur, k};
                auto cit = inv_trig_sc_cache.find(key);
                if (cit != inv_trig_sc_cache.end()) {
                    return cit->second;
                }
                // Exact Chebyshev / double-angle identities for sin/cos(k * {acos, asin, atan2}).
                nir_def *c1 = nullptr;
                nir_def *s1 = nullptr;
                nir_def *one = nir_imm_float(&b, 1.0f);
                nir_def *zero = nir_imm_float(&b, 0.0f);
                if (orig->kind == InvTrigOrigin::Atan2) {
                    nir_def *ay = orig->a;
                    nir_def *ax = orig->b;
                    nir_def *r2 = nir_ffma(&b, ax, ax, nir_fmul(&b, ay, ay));
                    nir_def *r2_zero = nir_feq(&b, r2, zero);
                    nir_def *inv_r = nir_frsq(&b, nir_bcsel(&b, r2_zero, one, r2));
                    c1 = nir_bcsel(&b, r2_zero, one, nir_fmul(&b, ax, inv_r));
                    s1 = nir_fmul(&b, ay, inv_r);
                } else {
                    nir_def *clamped = nir_fmin(&b, nir_fmax(&b, orig->a, nir_imm_float(&b, -1.0f)), one);
                    nir_def *rad = nir_fsqrt(&b, nir_fmax(&b, nir_ffma(&b, nir_fneg(&b, clamped), clamped, one), zero));
                    if (orig->kind == InvTrigOrigin::Acos) {
                        c1 = clamped;
                        s1 = rad;
                    } else {
                        s1 = clamped;
                        c1 = rad;
                    }
                }
                unsigned n = static_cast<unsigned>(k < 0 ? -k : k);
                nir_def *cur_c = c1;
                nir_def *cur_s = s1;
                nir_def *acc_c = nullptr;
                nir_def *acc_s = nullptr;
                nir_def *neg_one = nir_imm_float(&b, -1.0f);
                while (n != 0u) {
                    if ((n & 1u) != 0u) {
                        if (!acc_c) {
                            acc_c = cur_c;
                            acc_s = cur_s;
                        } else {
                            nir_def *nc = nir_ffma(&b, acc_c, cur_c, nir_fneg(&b, nir_fmul(&b, acc_s, cur_s)));
                            nir_def *ns = nir_ffma(&b, acc_s, cur_c, nir_fmul(&b, acc_c, cur_s));
                            acc_c = nc;
                            acc_s = ns;
                        }
                    }
                    n >>= 1u;
                    if (n != 0u) {
                        nir_def *two_c = nir_fadd(&b, cur_c, cur_c);
                        nir_def *nc = nir_ffma(&b, two_c, cur_c, neg_one);
                        nir_def *ns = nir_fmul(&b, two_c, cur_s);
                        cur_c = nc;
                        cur_s = ns;
                    }
                }
                if (k < 0) {
                    acc_s = nir_fneg(&b, acc_s);
                }
                std::pair<nir_def *, nir_def *> sc {acc_s, acc_c};
                inv_trig_sc_cache[key] = sc;
                return sc;
            };

            auto folded_sc = try_fold_inv_trig(x);
            if (m.find("sincos.") == 0 && inst.operands.size() >= 3) {
                res = folded_sc.first ? folded_sc.first : nir_fsin(&b, x);
                nir_def *cval = folded_sc.second ? folded_sc.second : nir_fcos(&b, x);
                const uint32_t ptr_vid = inst.operands[2];
                auto ap = alloca_paths.find(ptr_vid);
                if (ap != alloca_paths.end()) {
                    nir_deref_instr *deref = materialize_alloca_deref(ap->second);
                    if (deref) {
                        if (ap->second.is_counted_array &&
                            (glsl_type_is_array_or_matrix(deref->type) ||
                             (glsl_type_is_vector(deref->type) && cval->num_components == 1u))) {
                            deref = nir_build_deref_array_imm(&b, deref, 0);
                        }
                        const unsigned dst_comps = glsl_get_vector_elements(deref->type);
                        const unsigned dst_bits = glsl_get_bit_size(deref->type);
                        nir_def *sv_def = resize_vec(&b, cval, dst_comps);
                        if (sv_def->bit_size != dst_bits) {
                            sv_def = nir_f2fN(&b, sv_def, dst_bits);
                        }
                        nir_store_deref(&b, deref, sv_def, (1u << dst_comps) - 1u);
                        if (deref->var) {
                            local_var_last_def.erase(deref->var);
                        }
                    }
                } else {
                    const uint32_t aspace = get_ptr_space(ptr_vid);
                    const uint32_t elem_align = std::max<uint32_t>(1u, cval->bit_size / 8u);
                    const uint32_t known_align = get_known_ptr_align(ptr_vid);
                    const uint32_t align =
                        known_align ? std::min<uint32_t>(known_align, get_ptr_max_align(ptr_vid)) : elem_align;
                    nir_def *addr = get_val(ptr_vid);
                    if (aspace == kAddrSpaceObjectPayload) {
                        emit_store_task_payload(&b, cval, coerce_bits(&b, addr, 32, false), align);
                    } else if (aspace == kAddrSpaceThreadgroup) {
                        emit_store_shared(&b, cval, coerce_bits(&b, addr, 32, false), align, false);
                    } else if (aspace == kAddrSpacePrivate) {
                        emit_store_scratch(&b, cval, coerce_bits(&b, addr, 32, false), align);
                    } else {
                        emit_store_global(&b, cval, coerce_bits(&b, addr, 64, false), align, false, false);
                    }
                }
            } else if (m.find("sin.") == 0) {
                res = folded_sc.first ? folded_sc.first : nir_fsin(&b, x);
            } else {
                res = folded_sc.second ? folded_sc.second : nir_fcos(&b, x);
            }
        } else if (m.find("tan.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            res = nir_fdiv(&b, nir_fsin(&b, x), nir_fcos(&b, x));
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("atan2.") == 0 || m.find("atan.") == 0 || m.find("asin.") == 0 || m.find("acos.") == 0) {
            const bool fast_frag_trig = (b.shader && b.shader->info.stage == MESA_SHADER_FRAGMENT);
            auto build_atan_poly = [&](nir_def *z) -> nir_def * {
                const unsigned bs = z->bit_size;
                nir_def *z2 = nir_fmul(&b, z, z);
                nir_def *z4 = nir_fmul(&b, z2, z2);
                if (fast_frag_trig) {
                    // Degree-9 Estrin minimax on [0,1] (max_err 1.96e-5 rad, FMA depth 2).
                    nir_def *p01 = nir_ffma(&b, nir_imm_floatN_t(&b, -0.3315446193, bs), z2, nir_imm_floatN_t(&b, 0.9999647984, bs));
                    nir_def *p23 = nir_ffma(&b, nir_imm_floatN_t(&b, -0.0907520179, bs), z2, nir_imm_floatN_t(&b, 0.1844635575, bs));
                    nir_def *p4 = nir_imm_floatN_t(&b, 0.0232860077, bs);
                    nir_def *p = nir_ffma(&b, p4, nir_fmul(&b, z4, z4), nir_ffma(&b, p23, z4, p01));
                    return nir_fmul(&b, z, p);
                }
                // Degree-13 Estrin parallel FMA tree (max_err 6.93e-7 rad, depth 3 vs serial 7).
                nir_def *z8 = nir_fmul(&b, z4, z4);
                nir_def *p01 = nir_ffma(&b, nir_imm_floatN_t(&b, 0.1994653599, bs), z2, nir_imm_floatN_t(&b, -0.3332985605, bs));
                nir_def *p23 = nir_ffma(&b, nir_imm_floatN_t(&b, 0.0964200441, bs), z2, nir_imm_floatN_t(&b, -0.1390853351, bs));
                nir_def *p45 = nir_ffma(&b, nir_imm_floatN_t(&b, 0.0218612288, bs), z2, nir_imm_floatN_t(&b, -0.0559098861, bs));
                nir_def *q0 = nir_ffma(&b, p23, z4, p01);
                nir_def *q1 = nir_ffma(&b, nir_imm_floatN_t(&b, -0.004054058, bs), z4, p45);
                nir_def *p = nir_ffma(&b, q1, z8, q0);
                return nir_ffma(&b, nir_fmul(&b, p, z2), z, z);
            };
            auto build_atan1 = [&](nir_def *orig) -> nir_def * {
                const bool f16 = (orig->bit_size == 16u);
                nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
                const unsigned bs = x->bit_size;
                nir_def *t = nir_fabs(&b, x);
                nir_def *one = nir_imm_floatN_t(&b, 1.0, bs);
                nir_def *gt1 = nir_flt(&b, one, t);
                nir_def *z = nir_bcsel(&b, gt1, nir_frcp(&b, t), t);
                nir_def *p = build_atan_poly(z);
                nir_def *r = nir_bcsel(&b, gt1, nir_fsub(&b, nir_imm_floatN_t(&b, 1.5707963267948966, bs), p), p);
                r = nir_bcsel(&b, nir_flt_imm(&b, x, 0.0), nir_fneg(&b, r), r);
                return f16 ? nir_f2f16(&b, r) : r;
            };
            auto build_atan2 = [&](nir_def *orig_y, nir_def *orig_x) -> nir_def * {
                // Symmetric octant reduction in >=32-bit float to avoid f16 frcp overflow to Inf.
                const bool f16 = (orig_y->bit_size == 16u);
                nir_def *y = f16 ? nir_f2f32(&b, orig_y) : orig_y;
                nir_def *x = (orig_x->bit_size == 16u) ? nir_f2f32(&b, orig_x) : orig_x;
                const unsigned bs = y->bit_size;
                nir_def *pi = nir_imm_floatN_t(&b, 3.1415926535897932, bs);
                nir_def *half_pi = nir_imm_floatN_t(&b, 1.5707963267948966, bs);
                nir_def *zero = nir_imm_floatN_t(&b, 0.0, bs);
                nir_def *ax = nir_fabs(&b, x);
                nir_def *ay = nir_fabs(&b, y);
                nir_def *mn = nir_fmin(&b, ax, ay);
                nir_def *mx = nir_fmax(&b, ax, ay);
                nir_def *mx_zero = nir_feq(&b, mx, zero);
                nir_def *safe_mx = nir_bcsel(&b, mx_zero, nir_imm_floatN_t(&b, 1.0, bs), mx);
                nir_def *z = nir_fmul(&b, mn, nir_frcp(&b, safe_mx));
                nir_def *p = build_atan_poly(z);
                nir_def *r = nir_bcsel(&b, nir_flt(&b, ax, ay), nir_fsub(&b, half_pi, p), p);
                r = nir_bcsel(&b, nir_flt(&b, x, zero), nir_fsub(&b, pi, r), r);
                r = nir_bcsel(&b, nir_flt(&b, y, zero), nir_fneg(&b, r), r);
                r = nir_bcsel(&b, mx_zero, zero, r);
                return f16 ? nir_f2f16(&b, r) : r;
            };
            if (m.find("atan2.") == 0) {
                nir_def *ay = arg(0);
                nir_def *ax = arg(1);
                res = build_atan2(ay, ax);
                if (res && ay->bit_size == 32u && ax->bit_size == 32u &&
                    ay->num_components == 1u && ax->num_components == 1u) {
                    inv_trig_origins[res] = {InvTrigOrigin::Atan2, nir_cursor_current_block(b.cursor), ay, ax};
                }
            } else if (m.find("atan.") == 0) {
                res = build_atan1(arg(0));
            } else if (m.find("asin.") == 0) {
                nir_def *orig = arg(0);
                const bool f16 = (orig->bit_size == 16u);
                nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
                nir_def *one = nir_imm_floatN_t(&b, 1.0, x->bit_size);
                nir_def *zero = nir_imm_floatN_t(&b, 0.0, x->bit_size);
                nir_def *c = nir_fsqrt(&b, nir_fmax(&b, nir_fsub(&b, one, nir_fmul(&b, x, x)), zero));
                res = build_atan2(x, c);
                if (f16)
                    res = nir_f2f16(&b, res);
                else if (res && orig->bit_size == 32u && orig->num_components == 1u)
                    inv_trig_origins[res] = {InvTrigOrigin::Asin, nir_cursor_current_block(b.cursor), orig, nullptr};
            } else {
                // Direct Remez minimax acos(x) = sqrt(1 - |x|) * P(|x|), Estrin parallel FMA tree.
                nir_def *orig = arg(0);
                const bool f16 = (orig->bit_size == 16u);
                nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
                const unsigned bs = x->bit_size;
                nir_def *ax = nir_fabs(&b, x);
                nir_def *one = nir_imm_floatN_t(&b, 1.0, bs);
                nir_def *zero = nir_imm_floatN_t(&b, 0.0, bs);
                nir_def *s = nir_fsqrt(&b, nir_fmax(&b, nir_fsub(&b, one, ax), zero));
                nir_def *ax2 = nir_fmul(&b, ax, ax);
                nir_def *p = nullptr;
                if (fast_frag_trig) {
                    // Degree-4 Estrin minimax on [0,1] (max_err 1.09e-5 rad, FMA depth 2).
                    nir_def *p01 = nir_ffma(&b, nir_imm_floatN_t(&b, -0.2140506258, bs), ax, nir_imm_floatN_t(&b, 1.5707854593, bs));
                    nir_def *p23 = nir_ffma(&b, nir_imm_floatN_t(&b, -0.0351832642, bs), ax, nir_imm_floatN_t(&b, 0.0843038266, bs));
                    p = nir_ffma(&b, nir_imm_floatN_t(&b, 0.0083645495, bs), nir_fmul(&b, ax2, ax2), nir_ffma(&b, p23, ax2, p01));
                } else {
                    // Degree-7 Estrin minimax (max_err 7.55e-8 rad, FMA depth 3 vs serial 8).
                    nir_def *ax4 = nir_fmul(&b, ax2, ax2);
                    nir_def *p01 = nir_ffma(&b, nir_imm_floatN_t(&b, -0.21459849178791046, bs), ax, nir_imm_floatN_t(&b, 1.570796251296997, bs));
                    nir_def *p23 = nir_ffma(&b, nir_imm_floatN_t(&b, -0.05014502629637718, bs), ax, nir_imm_floatN_t(&b, 0.08897409588098526, bs));
                    nir_def *p45 = nir_ffma(&b, nir_imm_floatN_t(&b, -0.0169654730707407, bs), ax, nir_imm_floatN_t(&b, 0.030808255076408386, bs));
                    nir_def *p67 = nir_ffma(&b, nir_imm_floatN_t(&b, -0.0012370047625154257, bs), ax, nir_imm_floatN_t(&b, 0.006580885499715805, bs));
                    nir_def *q0 = nir_ffma(&b, p23, ax2, p01);
                    nir_def *q1 = nir_ffma(&b, p67, ax2, p45);
                    p = nir_ffma(&b, q1, ax4, q0);
                }
                nir_def *r = nir_fmul(&b, s, p);
                res = nir_bcsel(&b, nir_flt(&b, x, zero), nir_fsub(&b, nir_imm_floatN_t(&b, 3.1415926535897932, bs), r), r);
                if (f16)
                    res = nir_f2f16(&b, res);
                else if (res && orig->bit_size == 32u && orig->num_components == 1u)
                    inv_trig_origins[res] = {InvTrigOrigin::Acos, nir_cursor_current_block(b.cursor), orig, nullptr};
            }
        } else if (m.find("asinh.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            nir_def *ax = nir_fabs(&b, x);
            nir_def *one = nir_imm_floatN_t(&b, 1.0, x->bit_size);
            nir_def *ln = nir_fmul_imm(
                &b, nir_flog2(&b, nir_fadd(&b, ax, nir_fsqrt(&b, nir_ffma(&b, ax, ax, one)))), 0.6931471805599453);
            res = nir_bcsel(&b, nir_flt_imm(&b, x, 0.0), nir_fneg(&b, ln), ln);
            if (f16)
                res = nir_f2f16(&b, res);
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
            nir_def *orig_x = arg(0), *orig_y = arg(1);
            const bool f16 = (orig_x->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig_x) : orig_x;
            nir_def *y = (orig_y->bit_size == 16u) ? nir_f2f32(&b, orig_y) : orig_y;
            res = nir_fsub(&b, x, nir_fmul(&b, y, nir_ftrunc(&b, nir_fdiv(&b, x, y))));
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("copysign.") == 0) {
            nir_def *x = arg(0), *y = arg(1);
            const unsigned bs = x->bit_size;
            const uint64_t sign_bit = (bs == 16) ? 0x8000ULL : ((bs == 64) ? (1ULL << 63) : 0x80000000ULL);
            res = nir_ior(&b,
                          nir_iand(&b, x, nir_imm_intN_t(&b, static_cast<int64_t>(~sign_bit), bs)),
                          nir_iand(&b, y, nir_imm_intN_t(&b, static_cast<int64_t>(sign_bit), bs)));
        } else if (m.find("ldexp.") == 0) {
            nir_def *orig_x = arg(0);
            const bool f16 = (orig_x->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig_x) : orig_x;
            nir_def *e = nir_i2fN(&b, arg(1), x->bit_size);
            res = nir_fmul(&b, x, nir_fexp2(&b, e));
            if (f16)
                res = nir_f2f16(&b, res);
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
            if (bs == 32u && hi == lo) {
                res = nir_urol(&b, hi, coerce_bits(&b, arg(2), 32u, false));
            } else {
                nir_def *sh = nir_iand_imm(&b, coerce_bits(&b, arg(2), 32u, false), static_cast<int64_t>(bs - 1u));
                nir_def *inv = nir_isub(&b, nir_imm_int(&b, static_cast<int>(bs)), sh);
                res = nir_bcsel(&b, nir_ieq_imm(&b, sh, 0), hi, nir_ior(&b, nir_ishl(&b, hi, sh), nir_ushr(&b, lo, inv)));
            }
        } else if (m.find("fshr.") == 0) {
            nir_def *hi = arg(0), *lo = arg(1);
            const unsigned bs = lo->bit_size;
            if (bs == 32u) {
                res = nir_shfr(&b, hi, lo, coerce_bits(&b, arg(2), 32u, false));
            } else {
                nir_def *sh = nir_iand_imm(&b, coerce_bits(&b, arg(2), 32u, false), static_cast<int64_t>(bs - 1u));
                nir_def *inv = nir_isub(&b, nir_imm_int(&b, static_cast<int>(bs)), sh);
                res = nir_bcsel(&b, nir_ieq_imm(&b, sh, 0), lo, nir_ior(&b, nir_ushr(&b, lo, sh), nir_ishl(&b, hi, inv)));
            }
        } else if (m.find("rotate.") == 0) {
            nir_def *v = arg(0);
            const unsigned bs = v->bit_size;
            if (bs == 32u) {
                res = nir_urol(&b, v, coerce_bits(&b, arg(1), 32u, false));
            } else {
                nir_def *sh = nir_iand_imm(&b, coerce_bits(&b, arg(1), 32u, false), static_cast<int64_t>(bs - 1u));
                nir_def *inv = nir_isub(&b, nir_imm_int(&b, static_cast<int>(bs)), sh);
                res = nir_bcsel(&b, nir_ieq_imm(&b, sh, 0), v, nir_ior(&b, nir_ishl(&b, v, sh), nir_ushr(&b, v, inv)));
            }
        } else if (m.find("exp2.") == 0) {
            nir_def *x = arg(0);
            res = (x->bit_size == 16u) ? nir_f2f16(&b, nir_fexp2(&b, nir_f2f32(&b, x))) : nir_fexp2(&b, x);
        } else if (m.find("exp10.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            res = nir_fexp2(&b, nir_fmul_imm(&b, x, 3.3219280948873623));
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("exp.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            res = nir_fexp2(&b, nir_fmul_imm(&b, x, 1.4426950408889634));
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("log2.") == 0) {
            nir_def *x = arg(0);
            res = (x->bit_size == 16u) ? nir_f2f16(&b, nir_flog2(&b, nir_f2f32(&b, x))) : nir_flog2(&b, x);
        } else if (m.find("log10.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            res = nir_fmul_imm(&b, nir_flog2(&b, x), 0.3010299956639812);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("log.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            res = nir_fmul_imm(&b, nir_flog2(&b, x), 0.6931471805599453);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("pow.") == 0 || m.find("powr.") == 0) {
            nir_def *base = arg(0);
            nir_def *raw_exp = arg(1);
            const bool is_f16 = (base->bit_size == 16u);
            if (is_f16) {
                base = nir_f2f32(&b, base);
            }
            // Specialize common constant exponents in 32-bit float (also covers promoted FP16 pow/powr).
            // Guarded against nir_fp_preserve_nan on graphics since direct algebraic lowering runs here
            // instead of nak_nir_opt_fpow (which skips nir_fp_preserve_nan).
            float exp_val = 0.0f;
            bool is_const_f32 = false;
            if (base->bit_size == 32u && (raw_exp->bit_size == 32u || raw_exp->bit_size == 16u)) {
                nir_instr *ei = nir_def_instr(raw_exp);
                if (ei && ei->type == nir_instr_type_load_const) {
                    const nir_load_const_instr *lc = nir_instr_as_load_const(ei);
                    exp_val = (raw_exp->bit_size == 16u) ? static_cast<float>(nir_const_value_as_float(lc->value[0], 16u))
                                                         : lc->value[0].f32;
                    is_const_f32 = true;
                    for (unsigned c = 1u; c < raw_exp->num_components; ++c) {
                        const float cv = (raw_exp->bit_size == 16u)
                                             ? static_cast<float>(nir_const_value_as_float(lc->value[c], 16u))
                                             : lc->value[c].f32;
                        if (cv != exp_val) {
                            is_const_f32 = false;
                            break;
                        }
                    }
                }
            }
            nir_def *exp_arg = (is_f16 && raw_exp->bit_size == 16u) ? nir_f2f32(&b, raw_exp) : raw_exp;
            auto emit_uint_pow = [&](nir_def *x, unsigned n) -> nir_def * {
                nir_def *acc = nullptr;
                nir_def *cur = x;
                while (n != 0u) {
                    if ((n & 1u) != 0u) {
                        acc = acc ? nir_fmul(&b, acc, cur) : cur;
                    }
                    n >>= 1u;
                    if (n != 0u) {
                        cur = nir_fmul(&b, cur, cur);
                    }
                }
                return acc;
            };
            if (is_const_f32 && exp_val >= 2.0f && exp_val <= 32.0f && std::floor(exp_val) == exp_val) {
                res = emit_uint_pow(base, static_cast<unsigned>(exp_val));
            } else if (is_const_f32 && exp_val <= -2.0f && exp_val >= -16.0f && std::floor(exp_val) == exp_val) {
                res = nir_frcp(&b, emit_uint_pow(base, static_cast<unsigned>(-exp_val)));
            } else if (is_const_f32 && exp_val == 0.5f) {
                res = nir_fsqrt(&b, base);
            } else if (is_const_f32 && exp_val == -0.5f) {
                res = nir_frsq(&b, base);
            } else if (is_const_f32 && exp_val == 1.5f) {
                res = nir_fmul(&b, base, nir_fsqrt(&b, base));
            } else if (is_const_f32 && exp_val == 2.5f) {
                res = nir_fmul(&b, nir_fmul(&b, base, base), nir_fsqrt(&b, base));
            } else if (is_const_f32 && exp_val == -1.0f) {
                res = nir_frcp(&b, base);
            } else if (is_const_f32 && exp_val == -1.5f) {
                res = nir_frcp(&b, nir_fmul(&b, base, nir_fsqrt(&b, base)));
            } else if (is_const_f32 && exp_val == 1.0f) {
                res = base;
            } else {
                res = nir_fpow(&b, base, exp_arg);
            }
            if (is_f16) {
                res = nir_f2f16(&b, res);
            }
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
            if (v->bit_size == 16u) {
                nir_def *v32 = nir_f2f32(&b, v);
                res = nir_f2f16(&b, nir_fsqrt(&b, nir_fdot(&b, v32, v32)));
            } else {
                res = nir_fsqrt(&b, nir_fdot(&b, v, v));
            }
        } else if (m.find("normalize.") == 0) {
            nir_def *v = arg(0);
            if (is_compute) {
                if (v->bit_size == 16u) {
                    nir_def *v32 = nir_f2f32(&b, v);
                    res = nir_f2f16(&b, nir_fmul(&b, v32, nir_frsq(&b, nir_fdot(&b, v32, v32))));
                } else {
                    res = nir_fmul(&b, v, nir_frsq(&b, nir_fdot(&b, v, v)));
                }
            } else {
                // Guard zero/subnormal vectors on graphics stages so normalize(0) returns 0 instead
                // of 0 * +Inf = NaN (prevents NaN SDF gradients in QuartzCore Liquid Glass).
                const bool f16 = (v->bit_size == 16u);
                nir_def *vf = f16 ? nir_f2f32(&b, v) : v;
                const unsigned bs = vf->bit_size;
                nir_def *len2 = nir_fdot(&b, vf, vf);
                nir_def *zero_s = nir_imm_floatN_t(&b, 0.0, bs);
                nir_def *one_s = nir_imm_floatN_t(&b, 1.0, bs);
                nir_def *pos = nir_flt(&b, zero_s, len2);
                nir_def *safe_len2 = nir_bcsel(&b, pos, len2, one_s);
                nir_def *norm = nir_fmul(&b, vf, nir_frsq(&b, safe_len2));
                nir_def *zero_v = nir_replicate(&b, zero_s, vf->num_components);
                nir_def *out = nir_bcsel(&b, pos, norm, zero_v);
                res = f16 ? nir_f2f16(&b, out) : out;
            }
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
        } else if (m.find("unpack.") == 0) {
            b.fp_math_ctrl = nir_fp_no_fast_math;
            nir_def *u = coerce_bits(&b, arg(0), 32, false);
            nir_def *ch[4] {};
            unsigned count = 0;
            bool srgb = false;
            auto unpack_unorm = [&](unsigned shift, unsigned bits) {
                const uint32_t mask = (1u << bits) - 1u;
                nir_def *lane = nir_iand_imm(&b, nir_ushr_imm(&b, u, shift), mask);
                return nir_fmul_imm(&b, nir_u2f32(&b, lane), 1.0 / static_cast<double>(mask));
            };
            auto unpack_snorm = [&](unsigned shift, unsigned bits) {
                const uint32_t max_pos = (1u << (bits - 1u)) - 1u;
                nir_def *lane = nir_ishr_imm(&b, nir_ishl_imm(&b, u, 32u - shift - bits), 32u - bits);
                nir_def *scaled = nir_fmul_imm(&b, nir_i2f32(&b, lane), 1.0 / static_cast<double>(max_pos));
                return nir_fclamp(&b, scaled, nir_imm_float(&b, -1.0f), nir_imm_float(&b, 1.0f));
            };
            if (m.find("unpack.unorm4x8.") == 0) {
                count = 4;
                srgb = (m.find(".srgb.") != std::string::npos);
                for (unsigned i = 0; i < 4; ++i) {
                    ch[i] = unpack_unorm(i * 8u, 8u);
                }
            } else if (m.find("unpack.snorm4x8.") == 0) {
                count = 4;
                for (unsigned i = 0; i < 4; ++i) {
                    ch[i] = unpack_snorm(i * 8u, 8u);
                }
            } else if (m.find("unpack.unorm2x16.") == 0) {
                count = 2;
                for (unsigned i = 0; i < 2; ++i) {
                    ch[i] = unpack_unorm(i * 16u, 16u);
                }
            } else if (m.find("unpack.snorm2x16.") == 0) {
                count = 2;
                for (unsigned i = 0; i < 2; ++i) {
                    ch[i] = unpack_snorm(i * 16u, 16u);
                }
            } else if (m.find("unpack.unorm.rgb565.") == 0) {
                count = 3;
                ch[0] = unpack_unorm(0u, 5u);
                ch[1] = unpack_unorm(5u, 6u);
                ch[2] = unpack_unorm(11u, 5u);
            } else if (m.find("unpack.unorm.rgb10a2.") == 0) {
                count = 4;
                ch[0] = unpack_unorm(0u, 10u);
                ch[1] = unpack_unorm(10u, 10u);
                ch[2] = unpack_unorm(20u, 10u);
                ch[3] = unpack_unorm(30u, 2u);
            }
            if (count > 0) {
                if (srgb) {
                    for (unsigned i = 0; i < 3; ++i) {
                        nir_def *lo = nir_fmul_imm(&b, ch[i], 1.0 / 12.92);
                        nir_def *base = nir_fmax(&b,
                                                 nir_fmul_imm(&b, nir_fadd_imm(&b, ch[i], 0.055), 1.0 / 1.055),
                                                 nir_imm_float(&b, 1e-7f));
                        nir_def *hi = nir_fexp2(&b, nir_fmul_imm(&b, nir_flog2(&b, base), 2.4));
                        ch[i] = nir_bcsel(&b, nir_fle_imm(&b, ch[i], 0.04045), lo, hi);
                    }
                }
                res = nir_vec(&b, ch, count);
                if (scalar_bit_size(mod, inst.type_id) == 16u) {
                    res = nir_f2f16(&b, res);
                }
            }
        } else if (m.find("pack.") == 0) {
            b.fp_math_ctrl = nir_fp_no_fast_math;
            nir_def *v = arg(0);
            if (v->bit_size != 32u) {
                v = nir_f2f32(&b, v);
            }
            auto pack_unorm = [&](nir_def *c, unsigned shift, unsigned bits) {
                const uint32_t mask = (1u << bits) - 1u;
                nir_def *q = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, c), mask)));
                return nir_ishl_imm(&b, nir_iand_imm(&b, q, mask), shift);
            };
            auto pack_snorm = [&](nir_def *c, unsigned shift, unsigned bits) {
                const uint32_t mask = (1u << bits) - 1u;
                const uint32_t max_pos = (1u << (bits - 1u)) - 1u;
                nir_def *cl = nir_fclamp(&b, c, nir_imm_float(&b, -1.0f), nir_imm_float(&b, 1.0f));
                nir_def *q = nir_f2i32(&b, nir_fround_even(&b, nir_fmul_imm(&b, cl, max_pos)));
                return nir_ishl_imm(&b, nir_iand_imm(&b, q, mask), shift);
            };
            nir_def *packed = nullptr;
            if (m.find("pack.unorm4x8.") == 0 && v->num_components >= 4u) {
                const bool srgb = (m.find(".srgb.") != std::string::npos);
                packed = nir_imm_int(&b, 0);
                for (unsigned i = 0; i < 4; ++i) {
                    nir_def *c = nir_channel(&b, v, i);
                    if (srgb && i < 3) {
                        nir_def *cl = nir_fsat(&b, c);
                        nir_def *lo = nir_fmul_imm(&b, cl, 12.92);
                        nir_def *base = nir_fmax(&b, cl, nir_imm_float(&b, 1e-7f));
                        nir_def *hi = nir_fadd_imm(
                            &b,
                            nir_fmul_imm(&b, nir_fexp2(&b, nir_fmul_imm(&b, nir_flog2(&b, base), 1.0 / 2.4)), 1.055),
                            -0.055);
                        c = nir_bcsel(&b, nir_fle_imm(&b, cl, 0.0031308), lo, hi);
                    }
                    packed = nir_ior(&b, packed, pack_unorm(c, i * 8u, 8u));
                }
            } else if (m.find("pack.snorm4x8.") == 0 && v->num_components >= 4u) {
                packed = nir_imm_int(&b, 0);
                for (unsigned i = 0; i < 4; ++i) {
                    packed = nir_ior(&b, packed, pack_snorm(nir_channel(&b, v, i), i * 8u, 8u));
                }
            } else if (m.find("pack.unorm2x16.") == 0 && v->num_components >= 2u) {
                packed = nir_ior(
                    &b, pack_unorm(nir_channel(&b, v, 0), 0u, 16u), pack_unorm(nir_channel(&b, v, 1), 16u, 16u));
            } else if (m.find("pack.snorm2x16.") == 0 && v->num_components >= 2u) {
                packed = nir_ior(
                    &b, pack_snorm(nir_channel(&b, v, 0), 0u, 16u), pack_snorm(nir_channel(&b, v, 1), 16u, 16u));
            } else if (m.find("pack.unorm.rgb565.") == 0 && v->num_components >= 3u) {
                packed = nir_ior(
                    &b,
                    nir_ior(&b, pack_unorm(nir_channel(&b, v, 0), 0u, 5u), pack_unorm(nir_channel(&b, v, 1), 5u, 6u)),
                    pack_unorm(nir_channel(&b, v, 2), 11u, 5u));
            } else if (m.find("pack.unorm.rgb10a2.") == 0 && v->num_components >= 4u) {
                packed = nir_ior(
                    &b,
                    nir_ior(
                        &b, pack_unorm(nir_channel(&b, v, 0), 0u, 10u), pack_unorm(nir_channel(&b, v, 1), 10u, 10u)),
                    nir_ior(
                        &b, pack_unorm(nir_channel(&b, v, 2), 20u, 10u), pack_unorm(nir_channel(&b, v, 3), 30u, 2u)));
            }
            if (packed) {
                res = coerce_bits(&b, packed, scalar_bit_size(mod, inst.type_id), false);
            }
        }

        b.fp_math_ctrl = saved_fp;

        if (!res) {
            err = "unsupported call: " + cname;
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            return;
        }
        if (inst.result_val != kInvalidId) {
            if (is_bfloat_type(inst.type_id) && res->bit_size == 32u) {
                res = f32_to_bf16(res);
            }
            bind_val(inst.result_val, res);
        }
    }
}

}
