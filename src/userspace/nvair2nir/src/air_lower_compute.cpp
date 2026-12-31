//
// air_lower_compute.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

#include "compiler/nir/nir_format_convert.h"
#include "nouveau/compiler/nak_private.h"

#include <bit>
#include <limits>

namespace nvair {

static constexpr uint32_t kQuadSize = 4;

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
            merge_aggregate_meta(inline_ret_agg_meta, av.meta);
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
    nir_def *d = get_carried_val(rv);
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
                                               const std::vector<AggValue> *pre_agg_args,
                                               IndirectReturn *merged) {
    const bool same_module = (&callee_mod == &mod);
    AirToNirConverter sub(callee_mod, ep, callee, callee_opts, nir, b.impl, refl, err);
    bind_stage_arguments(inst, sub);
    sub.patch_ids = patch_ids;
    if (auto site = pointer_facts.calls.find(&inst); site != pointer_facts.calls.end()) {
        if (auto it = site->second.find(&callee); it != site->second.end())
            sub.pointer_facts = std::move(it->second);
    }
    if (opencl_pointers) {
        auto call = opencl_pointers->calls.find(&inst);
        if (call != opencl_pointers->calls.end())
            sub.opencl_pointers = &call->second;
    }
    sub.target_sm = target_sm;
    sub.scratch_layout = scratch_layout;
    sub.rodata_pool = rodata_pool;
    if (same_module) {
        sub.const_global_bytes = const_global_bytes;
        sub.defined_func_const_globals = defined_func_const_globals;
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
        const bool has_op = 1u + k < inst.operands.size() && inst.operands[1u + k] != kInvalidId;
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
                                   : (has_op ? get_carried_val(op_vid) : make_zero_def(&b, callee_mod, param_ty));
        }
    }

    sub.dynamic_shared = dynamic_shared;
    sub.shared_capacity = shared_capacity;
    sub.b.cursor = b.cursor;
    for (size_t k = 0; k < nargs; ++k) {
        const uint32_t param_vid = callee.arg_vals[k];
        const AirValue *pv = get_value(callee_mod, &callee, param_vid);
        const uint32_t param_ty = pv ? pv->type_id : kInvalidId;
        const bool has_op = 1u + k < inst.operands.size() && inst.operands[1u + k] != kInvalidId;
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
                if (sub.ptr_addrspace[param_vid] == kAddrSpaceThreadgroup)
                    sub.shared_ranges[param_vid] = shared_range(op_vid);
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
                if (readonly_call_argument(inst, static_cast<uint32_t>(k + 1u)) ||
                    fn_pa.is_readonly ||
                    write_protected_ptrs.count(op_vid))
                    sub.write_protected_ptrs.insert(param_vid);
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
                if (const auto mask = scratch_mask(op_vid))
                    sub.scratch_ptr_mask[param_vid] = mask;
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

    sub.shared_globals = std::move(shared_globals);
    sub.run_body();
    collectives.merge(sub.collectives);
    shared_capacity = sub.shared_capacity;
    unavailable_values.insert(sub.unavailable_values.begin(), sub.unavailable_values.end());
    if (sub.fatal_status != NVAIR_OK)
        fatal_status = sub.fatal_status;
    b.cursor = sub.b.cursor;
    shared_globals = std::move(sub.shared_globals);
    if (same_module)
        const_global_rodata_offsets = std::move(sub.const_global_rodata_offsets);

    if (merged && has_ret) {
        if (sub.inline_has_ret_meta)
            merged->scalar =
                merged->scalar ? merge_leaf_meta(*merged->scalar, sub.inline_ret_meta) : sub.inline_ret_meta;
        merge_aggregate_meta(merged->aggregate, sub.inline_ret_agg_meta);
    } else if (has_ret && !use_ext_ret) {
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
        // A truncated prefix cannot establish that all pointer leaves agree.
        if (agg_leaf_count(mod_a, ty_a) > kMaxAggLeaves || agg_leaf_count(mod_b, ty_b) > kMaxAggLeaves)
            return false;
        std::vector<uint32_t> la, lb;
        flatten_agg_leaves(mod_a, ty_a, la);
        flatten_agg_leaves(mod_b, ty_b, lb);
        if (la.size() != lb.size()) {
            return false;
        }
        for (size_t i = 0; i < la.size(); ++i) {
            if (!air_type_shape_compatible(mod_a, la[i], mod_b, lb[i])) {
                return false;
            }
        }
        return true;
    }
    const bool ptr_a = is_pointer_type(mod_a, ty_a);
    const bool ptr_b = is_pointer_type(mod_b, ty_b);
    if (ptr_a || ptr_b)
        return ptr_a && ptr_b && mod_a.types[ty_a].addrspace == mod_b.types[ty_b].addrspace;
    return value_num_components(mod_a, ty_a) == value_num_components(mod_b, ty_b) &&
           scalar_bit_size(mod_a, ty_a) == scalar_bit_size(mod_b, ty_b) &&
           is_float_type(mod_a, ty_a) == is_float_type(mod_b, ty_b);
}

bool AirToNirConverter::callee_matches_call(const AirInst &inst,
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
        // The runtime stores front_facing as i8 before any world-space matrix columns.
        if (!callee_mod.is_raytracing_runtime || callee.name.find(".triangle_data") == std::string::npos)
            return false;
        const auto &a = mod.types[inst.type_id].fields;
        const auto &callee_fields = callee_mod.types[callee_ret_ty].fields;
        constexpr size_t transform_columns = 2 * 4;
        const size_t tail = callee.name.ends_with(".world_space_data") ? transform_columns : 0;
        if (a.size() <= tail || a.size() != callee_fields.size())
            return false;
        const size_t facing = a.size() - tail - 1;
        if (a[facing] >= mod.types.size() ||
            callee_fields[facing] >= callee_mod.types.size() ||
            mod.types[a[facing]].kind != TypeKind::Integer ||
            mod.types[a[facing]].bit_width != 1 ||
            callee_mod.types[callee_fields[facing]].kind != TypeKind::Integer ||
            callee_mod.types[callee_fields[facing]].bit_width != 8)
            return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (i != facing && !air_type_shape_compatible(mod, a[i], callee_mod, callee_fields[i]))
                return false;
    }
    for (size_t k = 0; k < call_argc; ++k) {
        const AirValue *ov = get_value(mod, &fn, inst.operands[1 + k]);
        const AirValue *pv = get_value(callee_mod, &callee, callee.arg_vals[k]);
        if (!ov || !pv) {
            if (callee_mod.is_raytracing_runtime)
                return false;
            continue;
        }
        if (!air_type_shape_compatible(mod, ov->type_id, callee_mod, pv->type_id)) {
            return false;
        }
    }
    return true;
}

std::vector<AirToNirConverter::IndirectCand> AirToNirConverter::indirect_candidates(const AirInst &inst) const {
    if (inline_depth >= kMaxInlineDepth)
        return {};
    std::vector<IndirectCand> cands;
    std::unordered_set<uint32_t> seen_ids;

    if (linked_units) {
        for (const auto &unit : *linked_units) {
            const uint32_t id32 = static_cast<uint32_t>(unit.function_id);
            if (unit.function_index >= unit.mod.functions.size() || !id32 || seen_ids.count(id32)) {
                continue;
            }
            const auto *picked = &unit.mod.functions[unit.function_index];
            if (unit.callback) {
                auto call = unit.callback->calls.find(&inst);
                if (call != unit.callback->calls.end())
                    cands.push_back({id32, 0u, &unit.mod, picked, &unit.opts, &call->second, &unit.callback->entry});
            } else if (!mod.is_raytracing_runtime && callee_matches_call(inst, unit.mod, *picked)) {
                seen_ids.insert(id32);
                cands.push_back(IndirectCand {id32, 0u, &unit.mod, picked, &unit.opts, &inst});
            }
        }
    }
    if (mod.is_raytracing_runtime)
        return cands;
    for (const auto &f : mod.functions) {
        if (!callee_matches_call(inst, mod, f)) {
            continue;
        }
        if (f.name.rfind("air.", 0) == 0 || f.name.rfind("llvm.", 0) == 0) {
            continue;
        }
        const uint32_t id_name = static_cast<uint32_t>(hash_visible_function(f.name.c_str(),
                                                                             nullptr,
                                                                             0u,
                                                                             opts ? opts->function_constants : nullptr,
                                                                             opts ? opts->num_function_constants : 0u));
        const uint32_t id_bc =
            mod.source_bitcode ? static_cast<uint32_t>(hash_visible_function(f.name.c_str(),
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
            cands.push_back(IndirectCand {primary, secondary, &mod, &f, opts, &inst});
        }
    }

    return cands;
}

bool AirToNirConverter::try_lower_indirect_call(const AirInst &inst) {
    const auto cands = indirect_candidates(inst);
    IndirectReturn merged;
    const bool has_ret = (inst.result_val != kInvalidId &&
                          inst.type_id < mod.types.size() &&
                          mod.types[inst.type_id].kind != TypeKind::Void);
    if (cands.empty() && !mod.is_raytracing_runtime)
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
        if (cands[ci].callback)
            inline_intersection(cands[ci],
                                eval_args[IntersectionCallback::table_argument],
                                ret_var ? ret_var : ret_agg_vars[0],
                                ret_var ? nullptr : ret_agg_vars[1],
                                {});
        else
            inline_resolved_callee(inst,
                                   *cands[ci].cmod,
                                   *cands[ci].cfn,
                                   cands[ci].copts,
                                   ret_var,
                                   ret_agg_vars.empty() ? nullptr : &ret_agg_vars,
                                   &eval_args,
                                   &eval_agg_args,
                                   &merged);
        nir_push_else(&b, ifs.back());
    }
    if (!mod.is_raytracing_runtime)
        nir_jump(&b, nir_jump_halt);
    for (auto it = ifs.rbegin(); it != ifs.rend(); ++it) {
        nir_pop_if(&b, *it);
    }

    if (has_ret) {
        if (!ret_agg_vars.empty()) {
            AggValue av;
            for (nir_variable *v : ret_agg_vars) {
                av.fields.push_back(nir_load_var(&b, v));
            }
            av.meta = std::move(merged.aggregate);
            bind_agg(inst.result_val, av);
        } else if (ret_var) {
            if (merged.scalar)
                apply_leaf_meta(inst.result_val, *merged.scalar);
            bind_val(inst.result_val, nir_load_var(&b, ret_var));
        }
    }
    return true;
}

AirToNirConverter::InlineTarget AirToNirConverter::resolve_module_call(const std::string &cname,
                                                                       InlineTarget caller) const {
    if (cname.empty() || inline_depth >= kMaxInlineDepth)
        return {};
    if (!caller.module)
        caller = InlineTarget {&mod, &fn, opts};
    if (is_raytracing_intrinsic(cname) || caller.module->is_raytracing_runtime) {
        if (linked_units) {
            for (const auto &unit : *linked_units) {
                if (!unit.mod.is_raytracing_runtime || unit.function_index >= unit.mod.functions.size())
                    continue;
                const auto &f = unit.mod.functions[unit.function_index];
                if (f.name == cname)
                    return {&unit.mod, &f, &unit.opts};
            }
        }
        return {};
    }
    const auto base = strip_visible_fn_suffix(cname);
    auto matches = [&](const AirFunction &f) { return f.name == cname || f.name == base; };
    for (const auto &f : caller.module->functions) {
        if (!f.is_declaration && !f.blocks.empty() && matches(f) && &f != caller.function)
            return {caller.module, &f, caller.options};
    }
    if (linked_units) {
        for (const auto &unit : *linked_units) {
            if (unit.mod.is_raytracing_runtime || unit.callback || unit.function_index >= unit.mod.functions.size())
                continue;
            const auto &f = unit.mod.functions[unit.function_index];
            if (matches(f))
                return {&unit.mod, &f, &unit.opts};
        }
        // Anonymous libraries such as GLDBuiltins expose multiple definitions.
        for (const auto &unit : *linked_units) {
            if (unit.function_index != kInvalidId)
                continue;
            for (const auto &f : unit.mod.functions) {
                if (!f.is_declaration && !f.blocks.empty() && matches(f))
                    return {&unit.mod, &f, &unit.opts};
            }
        }
    }
    return {};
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
        if (matrix_store ? !check_call_output(inst, 2) : !check_memory_access(inst.operands[first], false))
            return;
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

            nak_nir_cmat_mul_add_flags flags {};
            flags.cmat_type = NAK_CMAT_TYPE_M16N8K8_FLOAT;
            flags.a_type = flags.b_type = GLSL_TYPE_FLOAT16;
            uint32_t cmat_flags;
            static_assert(sizeof(flags) == sizeof(cmat_flags));
            std::memcpy(&cmat_flags, &flags, sizeof(flags));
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

    if (!check_call_output(inst, 1) || (!fill && !check_memory_access(args[2], false)))
        return;
    const uint32_t dst = get_ptr_space(args[1]);
    const uint32_t src = fill ? kAddrSpacePrivate : get_ptr_space(args[2]);
    ConstGlobalPtr cg;
    const bool constant = !fill && resolve_const_global_ptr(args[2], cg);
    const bool unroll = fixed && length->int_val <= 4096u && !move;
    const bool reorder = unroll && !fill && (src == kAddrSpaceConstant || readonly_ptrs.count(args[2]));
    nir_def *to = coerce_bits(&b, get_val(args[1]), is_32bit_addrspace(dst) ? 32u : 64u, false);
    nir_def *from = nullptr;
    nir_def *byte = nullptr;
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
        from = const_global_address(args[2], cg);
    } else {
        from = coerce_bits(&b, get_val(args[2]), is_32bit_addrspace(src) ? 32u : 64u, false);
    }

    nir_def *size = unroll ? nir_imm_int(&b, static_cast<int>(length->int_val)) : get_val(args[3]);
    if (size->num_components != 1u || (size->bit_size != 32u && size->bit_size != 64u)) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "unsupported memory operation length";
        return;
    }
    nir_def *readable = src == kAddrSpaceThreadgroup ? shared_condition(args[2], from, size, true) : nullptr;
    nir_def *writable = dst == kAddrSpaceThreadgroup ? shared_condition(args[1], to, size, true) : nullptr;
    auto *guard = writable ? nir_push_if(&b, writable) : nullptr;
    auto transfer = [&](nir_def *index, uint32_t width) {
        const unsigned comps = std::max(1u, width / 4u);
        const unsigned bits = std::min(32u, width * 8u);
        nir_def *value = nullptr;
        if (fill) {
            nir_def *word = byte;
            if (bits > 8u)
                word = nir_imul_imm(
                    &b, nir_u2uN(&b, byte, bits), bits == 16u ? UINT16_MAX / UINT8_MAX : UINT32_MAX / UINT8_MAX);
            value = comps == 1u ? word : nir_replicate(&b, word, comps);
        } else if (immediate) {
            value = bytes_to_nir_imm(immediate, width, comps, bits);
            immediate += width;
        } else {
            nir_def *addr = nir_iadd(&b, from, coerce_bits(&b, index, from->bit_size, false));
            if (constant)
                value = emit_load_global(&b, comps, bits, addr, width, true);
            else if (src == kAddrSpaceObjectPayload)
                value = emit_load_task_payload(&b, comps, bits, addr, width);
            else if (src == kAddrSpaceThreadgroup) {
                auto *read = readable ? nir_push_if(&b, readable) : nullptr;
                value = end_shared(read, emit_load_shared(&b, comps, bits, addr, width));
            } else if (src == kAddrSpacePrivate)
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
        end_shared(guard);
        return;
    }

    if (dst == kAddrSpacePrivate)
        mark_dynamic_scratch_access(args[1]);
    if (!fill && !constant && src == kAddrSpacePrivate)
        mark_dynamic_scratch_access(args[2]);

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
    end_shared(guard);
}

nir_def *AirToNirConverter::dispatch_size() {
    if ((ep.stage == NVAIR_STAGE_COMPUTE || ep.stage == NVAIR_STAGE_OBJECT) && opts && opts->nonuniform_dispatch) {
        return emit_ldc(&b, 3, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_DISPATCH_TG_OFFSET), 4);
    }
    return nir_load_workgroup_size(&b);
}

nir_def *AirToNirConverter::group_position() {
    nir_def *group = nir_load_workgroup_id(&b);
    if ((ep.stage == NVAIR_STAGE_COMPUTE || ep.stage == NVAIR_STAGE_OBJECT) && opts && opts->nonuniform_dispatch) {
        nir_def *origin = emit_ldc(&b, 3, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_GROUP_ORIGIN_OFFSET), 4);
        group = nir_iadd(&b, group, origin);
    }
    return group;
}

nir_def *AirToNirConverter::global_position() {
    // A short edge group starts at the nominal stride but local indices use its physical size.
    if ((ep.stage == NVAIR_STAGE_COMPUTE || ep.stage == NVAIR_STAGE_OBJECT) && opts && opts->nonuniform_dispatch) {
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

bool AirToNirConverter::valid_opencl_access(const AirInst &inst, unsigned arg, unsigned bytes, bool write) const {
    const auto ptr = inst.operands[arg];
    const auto pointer = opencl_pointer(ptr);
    if (align_for_byte_offset(pointer.alignment, pointer.offset) < bytes)
        return false;
    if (!write)
        return true;
    const auto *callee = get_value(mod, &fn, inst.operands.front());
    if (!callee || callee->func_index >= mod.functions.size() || pointer.write_protected)
        return false;
    const auto call = mod.get_param_attr(inst.param_attr_id, arg);
    const auto decl = mod.get_param_attr(mod.functions[callee->func_index].param_attr_id, arg);
    return !call.is_readonly && !call.is_readnone && !decl.is_readonly && !decl.is_readnone;
}

bool AirToNirConverter::validate_collectives() {
    // Only after inlining and SSA construction can a caller's branch or loop make a helper divergent.
    nir_divergence_analysis_impl(b.impl, nir_divergence_across_subgroups);
    nir_foreach_block(block, b.impl) {
        nir_foreach_instr_safe(instr, block) {
            if (!collectives.count(instr))
                continue;
            if (block->divergent)
                return false;
            auto *intrinsic = nir_instr_as_intrinsic(instr);
            if (intrinsic->intrinsic == nir_intrinsic_barrier)
                continue;
            if (nir_src_is_divergent(&intrinsic->src[0]))
                return false;
            nir_instr_remove(instr);
        }
    }
    nir_progress(true, b.impl, nir_metadata_control_flow);
    return true;
}

struct NumericShape {
    unsigned lanes = 1;
    unsigned bits = 0;
    bool floating = false;

    bool matches(const AirModule &mod, uint32_t type) const {
        if (type >= mod.types.size())
            return false;
        if (lanes > 1) {
            const auto &vec = mod.types[type];
            if (vec.kind != TypeKind::Vector || vec.num_elems != lanes || vec.elem_type >= mod.types.size())
                return false;
            type = vec.elem_type;
        }
        const auto &elem = mod.types[type];
        if (floating)
            return elem.kind == (bits == 16 ? TypeKind::Half : TypeKind::Float);
        return elem.kind == TypeKind::Integer && elem.bit_width == bits;
    }

    bool matchesPointer(const AirModule &mod, const AirType &ptr) const {
        return ptr.kind == TypeKind::OpaquePointer || (ptr.kind == TypeKind::Pointer && matches(mod, ptr.elem_type));
    }

    bool parse(std::string_view suffix) {
        if (suffix.starts_with('v')) {
            suffix.remove_prefix(1);
            size_t end = suffix.find_first_of("if");
            if (end == std::string_view::npos)
                return false;
            auto width = suffix.substr(0, end);
            if (width == "2")
                lanes = 2;
            else if (width == "3")
                lanes = 3;
            else if (width == "4")
                lanes = 4;
            else if (width == "8")
                lanes = 8;
            else if (width == "16")
                lanes = 16;
            else
                return false;
            suffix.remove_prefix(end);
        }
        floating = suffix.starts_with('f');
        if (suffix == "i8")
            bits = 8;
        else if (suffix == "i16" || suffix == "f16")
            bits = 16;
        else if (suffix == "i32" || suffix == "f32")
            bits = 32;
        else if (suffix == "i64")
            bits = 64;
        else
            return false;
        return true;
    }
};

bool AirToNirConverter::opencl_event_type(uint32_t type) const {
    if (type >= mod.types.size())
        return false;
    const auto &handle = mod.types[type];
    if (handle.addrspace != kAddrSpaceThreadgroup)
        return false;
    if (handle.kind == TypeKind::OpaquePointer)
        return true;
    return handle.kind == TypeKind::Pointer &&
           handle.elem_type < mod.types.size() &&
           mod.types[handle.elem_type].kind == TypeKind::Opaque &&
           mod.types[handle.elem_type].name == "struct._work_group_event_t";
}

bool AirToNirConverter::lower_opencl_copy(const AirInst &inst, std::string_view name) {
    const auto &args = inst.operands;
    auto pointer = [&](unsigned type, unsigned space) {
        if (type >= mod.types.size())
            return false;
        const auto &t = mod.types[type];
        return (t.kind == TypeKind::Pointer || t.kind == TypeKind::OpaquePointer) && t.addrspace == space;
    };
    auto matches = [&](size_t i, unsigned space, const NumericShape *shape = nullptr) {
        const auto *v = get_value(mod, &fn, args[i]);
        return v &&
               pointer(v->type_id, space) &&
               get_ptr_space(args[i]) == space &&
               (!shape || shape->matchesPointer(mod, mod.types[v->type_id]));
    };
    auto integer = [&](unsigned i, unsigned bits) {
        const auto *v = get_value(mod, &fn, args[i]);
        return v &&
               v->type_id < mod.types.size() &&
               mod.types[v->type_id].kind == TypeKind::Integer &&
               mod.types[v->type_id].bit_width == bits;
    };
    auto require_uniform = [&](nir_def *value) {
        nir_use(&b, value);
        collectives.insert(nir_builder_last_instr(&b));
    };
    constexpr auto modes = static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global);
    if (name == "air.wait_wg_events") {
        if (args.size() != 3 || !integer(1, 32) || !matches(2, kAddrSpacePrivate) || inst.result_val != kInvalidId)
            return false;
        const auto &list = mod.types[get_value(mod, &fn, args[2])->type_id];
        if ((list.kind == TypeKind::Pointer && !opencl_event_type(list.elem_type)) ||
            !opencl_pointer(args[2]).event_list)
            return false;
        require_uniform(get_val(args[1]));
        require_uniform(get_val(args[2]));
        emit_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, modes);
        return true;
    }
    if (!opencl_event_type(inst.type_id) || inst.result_val == kInvalidId)
        return false;
    if (name == "air.get_null_wg_event") {
        if (args.size() != 1)
            return false;
        bind_val(inst.result_val, nir_imm_int(&b, 0));
        return true;
    }
    constexpr std::string_view stridedPrefix = "air.async_wg_strided_copy.";
    constexpr std::string_view copyPrefix = "air.async_wg_copy.";
    const bool strided = name.starts_with(stridedPrefix);
    if (args.size() != (strided ? 6 : 5) || !integer(3, 64) || (strided && !integer(4, 64)))
        return false;
    // AIR encodes the dependency token as a pointer, but the copy never dereferences it.
    const auto *event = get_value(mod, &fn, args.back());
    if (!event || !opencl_event_type(event->type_id))
        return false;
    name.remove_prefix(strided ? stridedPrefix.size() : copyPrefix.size());
    const bool toShared = name.starts_with("p3");
    const size_t dot = name.find('.');
    if (dot == std::string_view::npos ||
        dot <= 2 ||
        !name.starts_with(toShared ? "p3" : "p1") ||
        !name.substr(dot + 1).starts_with(toShared ? "p1" : "p3") ||
        name.substr(2, dot - 2) != name.substr(dot + 3))
        return false;
    NumericShape shape;
    if (!shape.parse(name.substr(2, dot - 2)))
        return false;
    const unsigned local = toShared ? 1 : 2, global = toShared ? 2 : 1;
    if (!matches(local, kAddrSpaceThreadgroup, &shape) ||
        !matches(global, kAddrSpaceDevice, &shape) ||
        hw_cbuf_ptrs.count(args[global]))
        return false;

    // Cooperate over the physical group, including edge groups. A three-lane array element includes its padding.
    const unsigned lanes = shape.lanes == 3 ? 4 : shape.lanes;
    const unsigned bytes = shape.bits / CHAR_BIT;
    const unsigned stride = lanes * bytes;
    if (!valid_opencl_access(inst, 1, bytes, true) || !valid_opencl_access(inst, 2, bytes, false))
        return false;
    auto *count = get_val(args[3]);
    auto *step = strided ? get_val(args[4]) : nir_imm_int64(&b, 1);
    auto *shared = get_val(args[local]);
    auto *device = get_val(args[global]);
    if (count->bit_size != 64 ||
        step->bit_size != 64 ||
        shared->bit_size != 32 ||
        device->bit_size != 64 ||
        count->num_components != 1 ||
        step->num_components != 1 ||
        shared->num_components != 1 ||
        device->num_components != 1)
        return false;
    require_uniform(count);
    if (strided)
        require_uniform(step);
    require_uniform(device);
    require_uniform(shared);
    require_uniform(get_val(args.back()));
    auto *size = nir_imul_imm(&b, count, stride);
    auto *valid = nir_uge(&b, nir_imm_int64(&b, UINT32_MAX), nir_iadd(&b, nir_u2u64(&b, shared), size));
    valid = nir_iand(&b, valid, nir_uge(&b, nir_imm_int64(&b, UINT32_MAX / stride), count));
    if (auto *fits = shared_condition(args[local], shared, size, true))
        valid = nir_iand(&b, valid, fits);
    auto *guard = nir_push_if(&b, valid);
    auto *dims = nir_load_workgroup_size(&b);
    auto *threads =
        nir_imul(&b, nir_channel(&b, dims, 0), nir_imul(&b, nir_channel(&b, dims, 1), nir_channel(&b, dims, 2)));
    auto *cursor = nir_local_variable_create(b.impl, glsl_uint64_t_type(), nullptr);
    nir_store_var(&b, cursor, nir_u2u64(&b, nir_load_local_invocation_index(&b)), 1);
    nir_push_loop(&b);
    auto *i = nir_load_var(&b, cursor);
    nir_break_if(&b, nir_uge(&b, i, count));
    auto *at = nir_iadd(&b, shared, nir_imul_imm(&b, nir_u2u32(&b, i), stride));
    auto *addr = nir_iadd(&b, device, nir_imul_imm(&b, nir_imul(&b, i, step), stride));
    for (unsigned lane = 0; lane < lanes; ++lane) {
        auto *s = nir_iadd_imm(&b, at, lane * bytes);
        auto *g = nir_iadd_imm(&b, addr, lane * bytes);
        if (toShared)
            emit_store_shared(&b, emit_load_global(&b, 1, shape.bits, g, bytes, false), s, bytes);
        else
            emit_store_global(&b, emit_load_shared(&b, 1, shape.bits, s, bytes), g, bytes);
    }
    nir_store_var(&b, cursor, nir_iadd(&b, i, nir_u2u64(&b, threads)), 1);
    nir_pop_loop(&b, nullptr);
    end_shared(guard);
    // Complete every copy before returning an opaque event, including chained copies.
    emit_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, modes);
    bind_val(inst.result_val, nir_imm_int(&b, 1));
    return true;
}

bool AirToNirConverter::lower_opencl_vector(const AirInst &inst, const std::string &name) {
    const bool load = name.starts_with("air.vload");
    const bool convert = name.find("_half.") != std::string::npos;
    const bool loadHalf = convert && load;
    const bool storeHalf = convert && !load;
    if (inst.operands.size() != (load ? 3u : 4u))
        return false;
    const uint32_t ptr = inst.operands.back();
    const uint32_t space = get_ptr_space(ptr);
    const bool shared = space == kAddrSpaceThreadgroup;
    const bool scratch = space == kAddrSpacePrivate;
    if ((!scratch && !shared && space != kAddrSpaceDevice && !(load && space == kAddrSpaceConstant)) ||
        hw_cbuf_ptrs.count(ptr))
        return false;
    const auto *arg = get_value(mod, &fn, inst.operands[1]);
    const auto *pointer = get_value(mod, &fn, ptr);
    if (!arg || !pointer || pointer->type_id >= mod.types.size() || mod.types[pointer->type_id].addrspace != space)
        return false;
    const unsigned type = load ? inst.type_id : arg->type_id;
    if (type >= mod.types.size() || load != (inst.result_val != kInvalidId))
        return false;
    const auto *offset = get_value(mod, &fn, inst.operands[load ? 1 : 2]);
    if (!offset || offset->type_id >= mod.types.size() || mod.types[offset->type_id].kind != TypeKind::Integer)
        return false;
    const auto offsetBits = mod.types[offset->type_id].bit_width;
    if (offsetBits != 32 && offsetBits != 64)
        return false;
    const std::string_view prefix = scratch                       ? "private."
                                    : shared                      ? "local."
                                    : space == kAddrSpaceConstant ? "constant."
                                                                  : "global.";
    std::string_view suffix = name;
    suffix.remove_prefix(name.find('.', sizeof("air.") - 1) + 1);
    if (!suffix.starts_with(prefix))
        return false;
    suffix.remove_prefix(prefix.size());
    if (storeHalf && opencl_rounding(name) != nir_rounding_mode_undef) {
        const auto dot = suffix.find('.');
        if (dot != 3)
            return false;
        suffix.remove_prefix(dot + 1);
    }
    NumericShape shape;
    if (!shape.parse(suffix) ||
        !shape.matches(mod, type) ||
        shape.lanes > NIR_MAX_VEC_COMPONENTS ||
        (!convert && shape.lanes == 1) ||
        (convert && (shape.bits != 32 || !shape.floating)))
        return false;
    const unsigned lanes = shape.lanes;
    const unsigned memBits = convert ? 16 : shape.bits;
    const NumericShape scalar {1, memBits, shape.floating};
    const unsigned bytes = memBits / CHAR_BIT;
    if (!scalar.matchesPointer(mod, mod.types[pointer->type_id]) ||
        !valid_opencl_access(inst, load ? 2 : 3, bytes, !load))
        return false;
    auto *value = load ? nullptr : get_val(inst.operands[1]);
    auto *index = get_val(inst.operands[load ? 1 : 2]);
    if (index->num_components != 1 ||
        index->bit_size != offsetBits ||
        (value && (value->num_components != lanes || value->bit_size != shape.bits)))
        return false;
    index = nir_u2u64(&b, index);
    const bool aligned = name.find("a_half.") != std::string::npos;
    const unsigned stride = (aligned && lanes == 3 ? 4 : lanes) * bytes;
    auto *base = get_val(ptr);
    if (base->num_components != 1 || base->bit_size != (shared || scratch ? 32 : 64))
        return false;
    auto *addr = nir_iadd(&b, nir_u2u64(&b, base), nir_imul_imm(&b, index, stride));
    nir_if *guard = nullptr;
    if (shared || scratch) {
        auto *valid = nir_uge(&b, nir_imm_int64(&b, UINT32_MAX - bytes * lanes), addr);
        valid = nir_iand(&b, valid, nir_uge(&b, nir_imm_int64(&b, UINT32_MAX / stride), index));
        addr = nir_u2u32(&b, addr);
        if (scratch) {
            const auto mask = scratch_mask(ptr);
            if (!std::has_single_bit(mask) || !scratch_layout)
                return false;
            const auto region = static_cast<size_t>(std::countr_zero(mask));
            if (region >= scratch_layout->regions.size())
                return false;
            const auto &range = scratch_layout->regions[region];
            if (bytes * lanes > range.end - range.start)
                return false;
            auto *relative = nir_iadd_imm(&b, addr, -static_cast<int64_t>(range.start));
            valid =
                nir_iand(&b, valid, nir_uge(&b, nir_imm_int(&b, range.end - range.start - bytes * lanes), relative));
            mark_scratch_regions_dynamic(mask);
        } else if (auto *fits = shared_condition(ptr, addr, nir_imm_int64(&b, bytes * lanes), true)) {
            valid = nir_iand(&b, valid, fits);
        }
        guard = nir_push_if(&b, valid);
    }
    nir_def *channels[NIR_MAX_VEC_COMPONENTS] {};
    for (unsigned i = 0; i < lanes; ++i) {
        auto *at = nir_iadd_imm(&b, addr, i * bytes);
        if (load) {
            auto *v = shared    ? emit_load_shared(&b, 1, memBits, at, bytes)
                      : scratch ? emit_load_scratch(&b, 1, memBits, at, bytes)
                                : emit_load_global(&b, 1, memBits, at, bytes, space == kAddrSpaceConstant);
            channels[i] = loadHalf ? nir_f2f32(&b, v) : v;
        } else {
            auto *v = nir_channel(&b, value, i);
            if (storeHalf) {
                const auto mode = opencl_rounding(name);
                v = nir_convert_alu_types(&b,
                                          16,
                                          v,
                                          nir_type_float32,
                                          nir_type_float16,
                                          mode == nir_rounding_mode_undef ? nir_rounding_mode_rtne : mode,
                                          false,
                                          nir_fp_no_fast_math);
            }
            if (shared)
                emit_store_shared(&b, v, at, bytes);
            else if (scratch)
                emit_store_scratch(&b, v, at, bytes);
            else
                emit_store_global(&b, v, at, bytes);
        }
    }
    if (load)
        bind_val(inst.result_val, end_shared(guard, nir_vec(&b, channels, lanes)));
    else
        end_shared(guard);
    return true;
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
    if (name == "air.wait_wg_events" ||
        name == "air.get_null_wg_event" ||
        name.starts_with("air.async_wg_copy.") ||
        name.starts_with("air.async_wg_strided_copy."))
        return lower_opencl_copy(inst, name) || invalid();
    if (name.starts_with("air.vload.") ||
        name.starts_with("air.vstore.") ||
        name.starts_with("air.vload_half.") ||
        name.starts_with("air.vloada_half.") ||
        name.starts_with("air.vstore_half.") ||
        name.starts_with("air.vstorea_half."))
        return lower_opencl_vector(inst, name) || invalid();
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
    nir_def *v = nullptr;
    if (work_dim || offset || global) {
        nir_def *base = opencl_buffer(&b, NVAIR_CL_DISPATCH_SLOT);
        if (work_dim) {
            bind_val(inst.result_val, emit_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 12), 4, true));
            return true;
        }
        // Each word is independently aligned and eligible for fixed constant-buffer reads.
        nir_def *offsets[3];
        for (unsigned i = 0; i < 3; ++i) {
            offsets[i] = emit_load_global(&b, 1, 32, i ? nir_iadd_imm(&b, base, 4 * i) : base, 4, true);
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

static bool valid_group_type(const AirModule &mod, uint32_t type_id, std::string_view type) {
    if (type_id >= mod.types.size())
        return false;
    const auto &ty = mod.types[type_id];
    const bool vector = ty.kind == TypeKind::Vector;
    const auto elem = vector ? ty.elem_type : type_id;
    if (elem >= mod.types.size() || (vector &&
                                     ty.num_elems != 2 &&
                                     ty.num_elems != 3 &&
                                     ty.num_elems != 4 &&
                                     ty.num_elems != 8 &&
                                     ty.num_elems != 16))
        return false;
    const auto &scalar = mod.types[elem];
    const bool integer = scalar.kind == TypeKind::Integer;
    const auto bits = scalar_bit_size(mod, elem);
    if (integer ? scalar.bit_width != bits || (bits != 8 && bits != 16 && bits != 32)
                : scalar.kind != TypeKind::Half && scalar.kind != TypeKind::Float)
        return false;
    const auto suffix =
        (vector ? "v" + std::to_string(ty.num_elems) : "") + (integer ? "i" : "f") + std::to_string(bits);
    return integer ? type == ".s." + suffix || type == ".u." + suffix : type == "." + suffix;
}

static nir_def *group_ballot(nir_builder *b, nir_def *predicate, bool quad) {
    auto *votes = nir_ballot(b, 1, NVAIR_WARP_SIZE, predicate);
    if (!quad)
        return votes;
    auto *base = nir_iand_imm(b, nir_load_subgroup_invocation(b), ~(kQuadSize - 1));
    return nir_iand_imm(b, nir_ushr(b, votes, base), BITFIELD_MASK(kQuadSize));
}

// NIR scans span the subgroup. A quad prefix includes only participating lanes in its own quad.
static nir_def *quad_scan(nir_builder *b, nir_def *data, nir_op op, bool inclusive) {
    auto *mask = group_ballot(b, nir_imm_true(b), true);
    auto *lane = nir_iand_imm(b, nir_load_subgroup_invocation(b), kQuadSize - 1);
    const auto identity = nir_alu_binop_identity(op, data->bit_size);
    auto *result = nir_replicate(b, nir_build_imm(b, 1, data->bit_size, &identity), data->num_components);
    for (unsigned i = 0; i < kQuadSize - 1; ++i) {
        auto *active = nir_ine_imm(b, nir_iand_imm(b, mask, 1u << i), 0);
        auto *value = emit_shuffle(b, nir_intrinsic_quad_broadcast, data, nir_imm_int(b, i));
        auto *include = nir_iand(b, active, nir_uge_imm(b, lane, i + 1));
        result = nir_bcsel(b, include, nir_build_alu2(b, op, result, value), result);
    }
    return inclusive ? nir_build_alu2(b, op, result, data) : result;
}

static nir_def *group_shuffle(nir_builder *b, std::string_view op, bool quad, nir_def *value, nir_def *index) {
    const auto shuffle = quad ? nir_intrinsic_quad_broadcast : nir_intrinsic_shuffle;
    auto *delta = nir_u2u32(b, index);
    if (op == "shuffle" || op == "broadcast" || op == "shuffle_xor") {
        if (quad)
            delta = nir_iand_imm(b, delta, kQuadSize - 1);
        if (op == "shuffle_xor")
            return emit_shuffle(b, nir_intrinsic_shuffle_xor, value, delta);
        const bool broadcast = !quad && op == "broadcast";
        return emit_shuffle(b, broadcast ? nir_intrinsic_read_invocation : shuffle, value, delta);
    }
    const bool down = op == "shuffle_down" || op == "shuffle_rotate_down";
    if (!down && op != "shuffle_up" && op != "shuffle_rotate_up")
        return nullptr;
    const bool rotate = op.starts_with("shuffle_rotate_");
    const unsigned width = quad ? kQuadSize : NVAIR_WARP_SIZE;
    if (!rotate) {
        // SHFL uses only the low lane bits. A full-width Metal shift leaves every lane unchanged.
        delta = nir_bcsel(b, nir_ult_imm(b, delta, width), delta, nir_imm_int(b, 0));
        if (!quad)
            return emit_shuffle(b, down ? nir_intrinsic_shuffle_down : nir_intrinsic_shuffle_up, value, delta);
    }
    auto *lane = nir_load_subgroup_invocation(b);
    if (quad)
        lane = nir_iand_imm(b, lane, kQuadSize - 1);
    auto *shifted = down ? nir_iadd(b, lane, delta) : nir_isub(b, lane, delta);
    auto *source =
        rotate ? nir_iand_imm(b, shifted, width - 1) : nir_bcsel(b, nir_ult_imm(b, shifted, width), shifted, lane);
    return emit_shuffle(b, shuffle, value, source);
}

nir_def *AirToNirConverter::lower_collective(const AirInst &inst, std::string_view name, bool quad) {
    const auto dot = name.find('.');
    const auto op = name.substr(0, dot);
    const auto suffix = dot == std::string_view::npos ? std::string_view() : name.substr(dot);
    const auto *input = inst.operands.size() == 2 ? get_value(mod, &fn, inst.operands[1]) : nullptr;
    auto integer = [&](uint32_t id, unsigned bits) {
        return id < mod.types.size() && mod.types[id].kind == TypeKind::Integer && mod.types[id].bit_width == bits;
    };
    if (op.starts_with("shuffle") || op == "broadcast") {
        if (inst.operands.size() != 3)
            return nullptr;
        auto *value = get_value(mod, &fn, inst.operands[1]);
        auto *index = get_value(mod, &fn, inst.operands[2]);
        if (!value ||
            value->type_id != inst.type_id ||
            !index ||
            (!integer(index->type_id, 16) && !integer(index->type_id, 32)) ||
            (suffix.empty() ? op != "shuffle" : !valid_group_type(mod, inst.type_id, suffix)))
            return nullptr;
        return group_shuffle(&b, op, quad, get_val(inst.operands[1]), get_val(inst.operands[2]));
    }
    if (op == "ballot" || op == "active_threads_mask" || op == "vote_all" || op == "vote_any") {
        const unsigned width = quad ? 16 : suffix == ".i32" ? 32 : 64;
        if (quad ? !suffix.empty() : suffix != ".i32" && suffix != ".i64")
            return nullptr;
        if (op == "vote_all" || op == "vote_any") {
            if (!integer(inst.type_id, 1) || !input || !integer(input->type_id, width))
                return nullptr;
            auto *mask = group_ballot(&b, nir_imm_true(&b), quad);
            auto *votes = nir_iand(&b, mask, nir_u2u32(&b, get_val(inst.operands[1])));
            return op == "vote_all" ? nir_ieq(&b, votes, mask) : nir_ine_imm(&b, votes, 0);
        }
        const bool active = op == "active_threads_mask";
        if (!integer(inst.type_id, width) ||
            (active ? inst.operands.size() != 1 : !input || !integer(input->type_id, 1)))
            return nullptr;
        auto *votes = group_ballot(&b, active ? nir_imm_true(&b) : get_val(inst.operands[1]), quad);
        return nir_u2uN(&b, votes, width);
    }
    if (name == "is_first") {
        if (!integer(inst.type_id, 1) || inst.operands.size() != 1)
            return nullptr;
        if (!quad)
            return nir_elect(&b, 1);
        auto *lane = nir_iand_imm(&b, nir_load_subgroup_invocation(&b), kQuadSize - 1);
        return nir_ieq(&b, lane, nir_find_lsb(&b, group_ballot(&b, nir_imm_true(&b), true)));
    }
    if (!input)
        return nullptr;
    if (name == "all" || name == "any") {
        if (!integer(inst.type_id, 1) || !integer(input->type_id, 1))
            return nullptr;
        auto *predicate = get_val(inst.operands[1]);
        if (quad)
            return name == "all" ? nir_quad_vote_all(&b, 1, predicate) : nir_quad_vote_any(&b, 1, predicate);
        return name == "all" ? nir_vote_all(&b, 1, predicate) : nir_vote_any(&b, 1, predicate);
    }
    if (input->type_id != inst.type_id || !valid_group_type(mod, inst.type_id, suffix))
        return nullptr;
    auto *data = get_val(inst.operands[1]);
    const auto bits = data->bit_size;
    if (op == "broadcast_first") {
        if (quad) {
            auto *first = nir_find_lsb(&b, group_ballot(&b, nir_imm_true(&b), true));
            return emit_shuffle(&b, nir_intrinsic_quad_broadcast, data, first);
        }
        auto *result = nir_read_first_invocation(&b, nir_u2u32(&b, data));
        return nir_u2uN(&b, result, bits);
    }
    const bool fp = is_float_type(mod, inst.type_id);
    const bool sign = suffix.starts_with(".s.");
    std::string_view action = op;
    constexpr std::string_view inc = "prefix_inclusive_", exc = "prefix_exclusive_";
    const bool inclusive = op.starts_with(inc);
    const bool scan = inclusive || op.starts_with(exc);
    if (scan)
        action.remove_prefix(inclusive ? inc.size() : exc.size());
    nir_op reduce;
    if (action == "sum")
        reduce = fp ? nir_op_fadd : nir_op_iadd;
    else if (action == "product")
        reduce = fp ? nir_op_fmul : nir_op_imul;
    else if (scan)
        return nullptr;
    else if (op == "min")
        reduce = fp ? nir_op_fmin : sign ? nir_op_imin : nir_op_umin;
    else if (op == "max")
        reduce = fp ? nir_op_fmax : sign ? nir_op_imax : nir_op_umax;
    else if (!fp && op == "and")
        reduce = nir_op_iand;
    else if (!fp && op == "or")
        reduce = nir_op_ior;
    else if (!fp && op == "xor")
        reduce = nir_op_ixor;
    else
        return nullptr;

    // NAK needs at least 32 bits for integer scans and reductions.
    if (!fp && bits < 32)
        data = sign ? nir_i2i32(&b, data) : nir_u2u32(&b, data);
    nir_def *result;
    if (!scan)
        result = nir_reduce(&b, data, reduce, quad ? kQuadSize : 0);
    else if (quad)
        result = quad_scan(&b, data, reduce, inclusive);
    else
        result = inclusive ? nir_inclusive_scan(&b, data, reduce) : nir_exclusive_scan(&b, data, reduce);
    return nir_u2uN(&b, result, bits);
}

static bool valid_shuffle_fill(
    const AirModule &mod, const AirFunction &fn, const AirInst &inst, std::string_view operation, bool quad) {
    if (inst.operands.size() != 5 ||
        (!operation.starts_with("up.") && !operation.starts_with("down.")) ||
        !valid_group_type(mod, inst.type_id, operation.substr(operation.find('.'))))
        return false;
    for (size_t i = 1; i < inst.operands.size(); ++i) {
        const auto *v = get_value(mod, &fn, inst.operands[i]);
        if (!v || v->type_id >= mod.types.size())
            return false;
        const auto &t = mod.types[v->type_id];
        if (i <= 2 ? v->type_id != inst.type_id : t.kind != TypeKind::Integer || t.bit_width != 16)
            return false;
        if (i == 4 && (v->kind == ValueKind::ConstNull || v->kind == ValueKind::ConstInt)) {
            const auto width = v->int_val;
            if (width < 2 || width > (quad ? kQuadSize : NVAIR_WARP_SIZE) || !std::has_single_bit(width))
                return false;
        }
    }
    return true;
}

bool AirToNirConverter::readonly_call_argument(const AirInst &inst, uint32_t index) const {
    if (mod.get_param_attr(inst.param_attr_id, index).is_readonly)
        return true;
    const auto *callee = get_value(mod, &fn, inst.operands.front());
    return callee &&
           callee->kind == ValueKind::Function &&
           callee->func_index < mod.functions.size() &&
           mod.get_param_attr(mod.functions[callee->func_index].param_attr_id, index).is_readonly;
}

bool AirToNirConverter::check_call_output(const AirInst &inst, uint32_t index) {
    const auto dst = inst.operands[index];
    if (readonly_call_argument(inst, index)) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "read-only output argument";
        return false;
    }
    return check_memory_access(dst, true);
}

static bool valid_icb_signature(const AirModule &mod,
                                const AirFunction &fn,
                                const AirInst &inst,
                                const AirValue &callee) {
    if (inst.explicit_type_id >= mod.types.size() ||
        callee.func_index >= mod.functions.size() ||
        inst.explicit_type_id != mod.functions[callee.func_index].func_type_id)
        return false;
    const auto &sig = mod.types[inst.explicit_type_id];
    if (sig.kind != TypeKind::Function ||
        sig.is_vararg ||
        sig.ret_type >= mod.types.size() ||
        mod.types[sig.ret_type].kind != TypeKind::Void ||
        sig.fields.size() < 2 ||
        sig.fields.size() + 1 != inst.operands.size())
        return false;
    for (size_t i = 0; i < sig.fields.size(); ++i) {
        const auto *v = get_value(mod, &fn, inst.operands[i + 1]);
        if (!v || sig.fields[i] >= mod.types.size())
            return false;
        if (v->type_id == sig.fields[i])
            continue;
        // A GEP can recover an element type even when the AIR declaration uses opaque pointers.
        const auto &param = mod.types[sig.fields[i]];
        if (param.kind != TypeKind::OpaquePointer ||
            !is_pointer_type(mod, v->type_id) ||
            mod.types[v->type_id].addrspace != param.addrspace ||
            scalar_bit_size(mod, v->type_id) != 64)
            return false;
    }
    return true;
}

static bool consume_icb_pointer(const AirModule &mod, uint32_t id, std::string_view &suffix, unsigned bits) {
    if (!is_pointer_type(mod, id))
        return false;
    const auto &type = mod.types[id];
    if (type.addrspace != kAddrSpaceDevice && type.addrspace != kAddrSpaceConstant)
        return false;
    if (!NumericShape {1, bits}.matchesPointer(mod, type) || scalar_bit_size(mod, id) != 64)
        return false;
    const auto tag = ".p" + std::to_string(type.addrspace) + "i" + std::to_string(bits);
    if (!suffix.starts_with(tag))
        return false;
    suffix.remove_prefix(tag.size());
    return true;
}

static bool valid_patch_command(const AirModule &mod, const AirType &sig, std::string_view suffix, bool indexed) {
    const unsigned extra = indexed ? 1 : 0;
    if (sig.fields.size() != 11 + extra)
        return false;
    for (unsigned i = 2; i <= 10 + extra; ++i) {
        const auto &type = mod.types[sig.fields[i]];
        if (i == 5 || (indexed && i == 6) || i == 8 + extra) {
            if (!consume_icb_pointer(mod, sig.fields[i], suffix, i == 5 ? 32 : 8))
                return false;
        } else if (i == 10 + extra ? type.kind != TypeKind::Float
                                   : type.kind != TypeKind::Integer || type.bit_width != 32) {
            return false;
        }
    }
    return suffix.empty();
}

nir_def *AirToNirConverter::icb_buffer_bytes(uint32_t id, nir_def *address) {
    auto *zero = nir_imm_int(&b, 0);
    const auto *binding = direct_buffer_binding(id);
    if (!binding) {
        // Argument buffers carry GPU addresses without a byte extent.
        return nir_bcsel(&b, nir_ine_imm(&b, address, 0), nir_imm_int(&b, UINT32_MAX), zero);
    }
    const auto off = NV_ROOT_CBUF_BUFFER_SIZES_OFFSET + binding->slot * sizeof(uint32_t);
    auto *size = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), alignof(uint32_t));
    const auto base_off = NV_ROOT_CBUF_BUFFERS_OFFSET + binding->slot * sizeof(uint64_t);
    auto *base =
        emit_ldc(&b, 1, 64, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(base_off)), alignof(uint64_t));
    auto *offset = nir_isub(&b, address, base);
    auto *valid = nir_iand(&b, nir_ine_imm(&b, base, 0), nir_ult(&b, offset, nir_u2u64(&b, size)));
    return nir_bcsel(&b, valid, nir_isub(&b, size, nir_u2u32(&b, offset)), zero);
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
    if (cname.starts_with("air.deallocate_intersection_query") && is_raytracing_intrinsic(cname)) {
        const auto *query = inst.operands.size() == 2 ? get_value(mod, &fn, inst.operands[1]) : nullptr;
        if (query &&
            is_pointer_type(mod, query->type_id) &&
            mod.types[query->type_id].addrspace == kAddrSpacePrivate &&
            inst.result_val == kInvalidId)
            return;
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Invalid intersection query release";
        return;
    }
    if (const auto target = resolve_module_call(cname); target.function) {
        if (target.module->query_data_size) {
            allocate_intersection_query(inst, target);
            return;
        }
        if (target.module->is_raytracing_runtime && !callee_matches_call(inst, *target.module, *target.function)) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "Incompatible ray tracing runtime call: " + cname;
            return;
        }
        inline_resolved_callee(inst, *target.module, *target.function, target.options, nullptr, nullptr);
        return;
    }
    if (lower_integer_call(inst, cname))
        return;
    if (cname == "air.get_buffer_size" || cname == "air.get_buffer_size.i32") {
        const auto *src = inst.operands.size() == 2 ? get_value(mod, &fn, inst.operands[1]) : nullptr;
        if (src &&
            inst.type_id < mod.types.size() &&
            mod.types[inst.type_id].kind == TypeKind::Integer &&
            mod.types[inst.type_id].bit_width == 32) {
            for (uint32_t i = 0; i < refl.num_bindings; ++i) {
                const auto &binding = refl.bindings[i];
                if (binding.kind != NVAIR_BINDING_BUFFER ||
                    binding.slot >= NV_ROOT_CBUF_MAX_BUFFERS ||
                    binding.array_size != 1)
                    continue;
                const bool direct =
                    !is_inlined && src->kind == ValueKind::Argument && src->arg_index == binding.arg_index;
                const bool index = src->type_id < mod.types.size() &&
                                   mod.types[src->type_id].kind == TypeKind::Integer &&
                                   mod.types[src->type_id].bit_width == 32 &&
                                   (src->kind == ValueKind::ConstInt || src->kind == ValueKind::ConstNull) &&
                                   src->int_val == binding.slot;
                if (!direct && !index)
                    continue;
                const auto offset = NV_ROOT_CBUF_BUFFER_SIZES_OFFSET + binding.slot * sizeof(uint32_t);
                bind_val(
                    inst.result_val,
                    emit_ldc(
                        &b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(offset)), alignof(uint32_t)));
                return;
            }
        }
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Unresolved AIR buffer size";
        return;
    }
    if (opts && opts->opencl_mode && lower_opencl_call(inst, cname)) {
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

    if (inst.operands.size() == 2 && (cname == "air.is_null_primitive_acceleration_structure" ||
                                      cname == "air.is_null_instance_acceleration_structure" ||
                                      cname == "air.is_null_intersection_function_table" ||
                                      cname == "air.is_null_visible_function_table")) {
        bind_val(inst.result_val, nir_ieq_imm(&b, arg(0), 0));
        return;
    }
    if (inst.operands.size() == 1 && (cname == "air.get_null_primitive_acceleration_structure" ||
                                      cname == "air.get_null_instance_acceleration_structure" ||
                                      cname == "air.get_null_intersection_function_table" ||
                                      cname == "air.get_null_visible_function_table" ||
                                      cname == "air.get_null_sampler")) {
        if (inst.result_val != kInvalidId)
            bind_val(inst.result_val, make_zero_def(&b, mod, inst.type_id));
        return;
    }

    const bool coherent_store = cname.starts_with("air.store.device_coherent.");
    if (coherent_store || cname.starts_with("air.load.device_coherent.")) {
        const uint32_t index = coherent_store ? 2u : 1u;
        if (index >= inst.operands.size() ||
            get_ptr_space(inst.operands[index]) != kAddrSpaceDevice ||
            (coherent_store ? !check_call_output(inst, index) : hw_cbuf_ptrs.count(inst.operands[index]) != 0)) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "invalid device-coherent memory operand";
            return;
        }
        nir_def *ptr = coerce_bits(&b, get_val(inst.operands[index]), 64, false);
        nir_def *val = coherent_store ? arg(0) : nullptr;
        const unsigned bits = val ? val->bit_size : scalar_bit_size(mod, inst.type_id);
        const uint32_t align =
            std::min<uint32_t>(std::max<uint32_t>(1u, bits / 8u), get_ptr_max_align(inst.operands[index]));
        if (coherent_store)
            emit_store_global(&b, val, ptr, align, true);
        else
            bind_val(inst.result_val,
                     emit_load_global(&b, value_num_components(mod, inst.type_id), bits, ptr, align, false, true));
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
        return nir_var_mem_shared | nir_var_mem_global | (opencl ? 0u : nir_var_image);
    };
    // Barriers: decode Metal mem_flags (operand 1) and thread_scope (operand 2) to avoid spurious L1/GPU flushes.
    if (cname.find("air.wg.barrier") == 0 ||
        cname.find("air.threadgroup_barrier") == 0 ||
        cname.find("air.simdgroup_barrier") == 0 ||
        cname.find("air.simdgroup.barrier") == 0) {
        const bool is_simd = (cname.find("air.simdgroup") == 0);
        if (!is_simd && !mesa_shader_stage_uses_workgroup(nir->info.stage)) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "Workgroup barrier outside a workgroup stage";
            return;
        }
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
            if (opts && opts->opencl_mode && exec_scope == SCOPE_WORKGROUP)
                collectives.insert(nir_builder_last_instr(&b));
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
        cname.starts_with("air.")) {
        const std::string_view name = cname;
        constexpr std::string_view end = "_command";
        const auto command = name.substr(0, name.find(end) + end.size());
        auto suffix = name.substr(command.size());
        const bool indexed = command == "air.draw_indexed_patches_render_command";
        const bool patch = indexed || command == "air.draw_patches_render_command";
        const bool vertex = command == "air.set_vertex_buffer_render_command";
        const bool fragment = command == "air.set_fragment_buffer_render_command";
        const bool buffer = vertex || fragment || command == "air.set_kernel_buffer_compute_command";
        const bool pipeline =
            cname == "air.set_pipeline_state_compute_command" || cname == "air.set_pipeline_state_render_command";
        const bool tg_memory = cname == "air.set_threadgroup_memory_length_compute_command";
        const bool reset = cname == "air.reset_compute_command" || cname == "air.reset_render_command";
        const bool set_barrier =
            cname == "air.set_barrier_compute_command" || cname == "air.set_barrier_render_command";
        const bool clear_barrier =
            cname == "air.clear_barrier_compute_command" || cname == "air.clear_barrier_render_command";
        const bool region = cname == "air.set_stage_in_region_compute_command";
        const bool threads = cname == "air.concurrent_dispatch_threads_compute_command";
        const bool groups = cname == "air.concurrent_dispatch_threadgroups_compute_command";
        const bool draw = cname == "air.draw_primitives_render_command";
        const bool draw_indexed = command == "air.draw_indexed_primitives_render_command";
        const bool is16 = suffix.ends_with("i16");
        auto valid_operands = [&] {
            if (!valid_icb_signature(mod, fn, inst, *cv))
                return false;
            const auto &sig = mod.types[inst.explicit_type_id];
            const auto &args = sig.fields;
            auto handle = [&](uint32_t id, std::string_view expected) {
                const auto &ptr = mod.types[id];
                return is_pointer_type(mod, id) &&
                       ptr.addrspace == kAddrSpaceDevice &&
                       scalar_bit_size(mod, id) == 64 &&
                       (ptr.kind == TypeKind::OpaquePointer || (ptr.elem_type < mod.types.size() &&
                                                                mod.types[ptr.elem_type].kind == TypeKind::Opaque &&
                                                                mod.types[ptr.elem_type].name == expected));
            };
            auto i32 = [&](unsigned i) { return NumericShape {1, 32}.matches(mod, args[i]); };
            if (!handle(args[0], "struct._command_buffer_t") || !i32(1))
                return false;
            if (patch)
                return valid_patch_command(mod, sig, suffix, indexed);
            if (buffer)
                return args.size() == (fragment ? 4 : 5) &&
                       consume_icb_pointer(mod, args[2], suffix, 8) &&
                       suffix.empty() &&
                       (fragment || NumericShape {1, 64}.matches(mod, args[3])) &&
                       i32(fragment ? 3 : 4);
            if (pipeline)
                return args.size() == 3 &&
                       handle(args[2],
                              command.ends_with("_compute_command") ? "struct._compute_pipeline_state_t"
                                                                    : "struct._render_pipeline_state_t");
            if (tg_memory)
                return args.size() == 4 && i32(2) && i32(3);
            if (region || threads || groups) {
                constexpr NumericShape dims {3, 32};
                return args.size() == 4 && dims.matches(mod, args[2]) && dims.matches(mod, args[3]);
            }
            if (draw)
                return args.size() == 7 && i32(2) && i32(3) && i32(4) && i32(5) && i32(6);
            if (draw_indexed)
                return args.size() == 8 &&
                       i32(2) &&
                       i32(3) &&
                       consume_icb_pointer(mod, args[4], suffix, is16 ? 16 : 32) &&
                       suffix.empty() &&
                       i32(5) &&
                       i32(6) &&
                       i32(7);
            return (reset || set_barrier || clear_barrier) && args.size() == 2;
        };
        if (!valid_operands()) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "Invalid indirect command: " + cname;
            return;
        }
        if (!check_call_output(inst, 1))
            return;
        auto *icb_va = arg(0);
        auto *cmd_idx = arg(1);
        nir_push_if(&b, nir_ine_imm(&b, icb_va, 0));
        auto header = [&](uint32_t off) {
            return emit_load_global(&b, 1, 32, nir_iadd_imm(&b, icb_va, off), alignof(uint32_t), true);
        };
        auto *valid = nir_iand(&b,
                               nir_ieq_imm(&b, header(offsetof(NVAirIcbHeader, magic)), NV_ICB_HEADER_MAGIC),
                               nir_ult(&b, cmd_idx, header(offsetof(NVAirIcbHeader, max_count))));
        nir_push_if(&b, valid);
        nir_def *slot_off =
            nir_iadd_imm(&b, nir_ishl_imm(&b, nir_u2u64(&b, cmd_idx), NV_ICB_SLOT_SHIFT), NV_ICB_HEADER_BYTES);
        nir_def *slot_va = nir_iadd(&b, icb_va, slot_off);
        auto st32 = [&](nir_def *v, uint32_t off) { emit_store_global(&b, v, nir_iadd_imm(&b, slot_va, off), 4); };
        auto st64 = [&](nir_def *v, uint32_t off) { emit_store_global(&b, v, nir_iadd_imm(&b, slot_va, off), 8); };
        auto ld32 = [&](uint32_t off) -> nir_def * {
            return emit_load_global(&b, 1, 32, nir_iadd_imm(&b, slot_va, off), 4, false);
        };

        if (!reset)
            nir_push_if(&b, nir_ine_imm(&b, ld32(NV_ICB_OFF_CMD_TYPE), NV_ICB_CMD_REJECTED));
        nir_def *allowed = nullptr;
        if (pipeline) {
            allowed = nir_ieq_imm(&b, header(offsetof(NVAirIcbHeader, inherit_pipeline)), 0);
        } else if (buffer || tg_memory) {
            const uint32_t field = tg_memory  ? offsetof(NVAirIcbHeader, max_tg_bindings)
                                   : vertex   ? offsetof(NVAirIcbHeader, max_vertex_bindings)
                                   : fragment ? offsetof(NVAirIcbHeader, max_fragment_bindings)
                                              : offsetof(NVAirIcbHeader, max_kernel_bindings);
            auto *index = arg(tg_memory || fragment ? 3 : 4);
            auto *limit = nir_umin(
                &b, header(field), nir_imm_int(&b, tg_memory ? NV_ROOT_CBUF_MAX_TG_BUFFERS : NV_ROOT_CBUF_MAX_BUFFERS));
            allowed = nir_ult(&b, index, limit);
            if (buffer)
                allowed = nir_iand(&b, allowed, nir_ieq_imm(&b, header(offsetof(NVAirIcbHeader, inherit_buffers)), 0));
        } else if (threads || groups || draw || draw_indexed || patch) {
            const auto mask = threads        ? NV_ICB_ALLOW_DISPATCH_THREADS
                              : groups       ? NV_ICB_ALLOW_DISPATCH_GROUPS
                              : draw         ? NV_ICB_ALLOW_DRAW
                              : draw_indexed ? NV_ICB_ALLOW_DRAW_INDEXED
                              : indexed      ? NV_ICB_ALLOW_PATCH_INDEXED
                                             : NV_ICB_ALLOW_PATCH;
            allowed = nir_ine_imm(&b, nir_iand_imm(&b, header(offsetof(NVAirIcbHeader, command_types)), mask), 0);
        }
        if (allowed)
            nir_push_if(&b, allowed);
        if (reset) {
            nir_def *z32 = nir_imm_int(&b, 0);
            st32(z32, NV_ICB_OFF_CMD_TYPE);
            st32(z32, NV_ICB_OFF_FLAGS);
            st64(nir_imm_int64(&b, 0), NV_ICB_OFF_PIPELINE_ID);
            st32(z32, NV_ICB_OFF_BUF_MASK_A);
            st32(z32, NV_ICB_OFF_BUF_MASK_B);
            st32(z32, NV_ICB_OFF_TG_MEM_MASK);
        } else if (pipeline) {
            st64(arg(2), NV_ICB_OFF_PIPELINE_ID);
            st32(nir_ior_imm(&b, ld32(NV_ICB_OFF_FLAGS), NV_ICB_FLAG_HAS_PIPELINE), NV_ICB_OFF_FLAGS);
        } else if (buffer) {
            auto *buf_va = arg(2);
            auto *bidx = arg(fragment ? 3 : 4);
            const unsigned buffers = fragment ? NV_ICB_OFF_BUFS_B : NV_ICB_OFF_BUFS_A;
            const unsigned mask = fragment ? NV_ICB_OFF_BUF_MASK_B : NV_ICB_OFF_BUF_MASK_A;
            auto *elem_off = nir_ishl_imm(&b, nir_u2u64(&b, bidx), 3);
            emit_store_global(&b, buf_va, nir_iadd(&b, nir_iadd_imm(&b, slot_va, buffers), elem_off), 8);
            auto *bit = nir_ishl(&b, nir_imm_int(&b, 1), bidx);
            st32(nir_ior(&b, ld32(mask), bit), mask);
            if (!fragment) {
                auto *stride = arg(3);
                auto *stride32 =
                    nir_bcsel(&b, nir_ult_imm(&b, stride, UINT32_MAX), nir_u2u32(&b, stride), nir_imm_int(&b, 0));
                auto *soff = nir_ishl_imm(&b, nir_u2u64(&b, bidx), 2);
                emit_store_global(
                    &b, stride32, nir_iadd(&b, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_VTX_STRIDES), soff), 4);
                auto *size = icb_buffer_bytes(inst.operands[3], buf_va);
                const unsigned sizes = vertex ? NV_ICB_OFF_VTX_SIZES : NV_ICB_OFF_KERNEL_SIZES;
                emit_store_global(&b, size, nir_iadd(&b, nir_iadd_imm(&b, slot_va, sizes), soff), 4);
            }
        } else if (tg_memory) {
            nir_def *tidx = arg(3);
            nir_def *toff = nir_ishl_imm(&b, nir_u2u64(&b, tidx), 2);
            emit_store_global(&b, arg(2), nir_iadd(&b, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_TG_MEM_LENS), toff), 4);
            nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), tidx);
            st32(nir_ior(&b, ld32(NV_ICB_OFF_TG_MEM_MASK), bit), NV_ICB_OFF_TG_MEM_MASK);
        } else if (region) {
            nir_def *orig = arg(2);
            nir_def *sz = arg(3);
            st32(nir_channel(&b, orig, 0), NV_ICB_OFF_P6);
            st32(nir_channel(&b, orig, 1), NV_ICB_OFF_P7);
            st32(nir_channel(&b, orig, 2), NV_ICB_OFF_P8);
            st32(nir_channel(&b, sz, 0), NV_ICB_OFF_P9);
            st32(nir_channel(&b, sz, 1), NV_ICB_OFF_P10);
            st32(nir_channel(&b, sz, 2), NV_ICB_OFF_P11);
            st32(nir_ior_imm(&b, ld32(NV_ICB_OFF_FLAGS), NV_ICB_FLAG_HAS_STAGE_IN), NV_ICB_OFF_FLAGS);
        } else if (set_barrier) {
            st32(nir_ior_imm(&b, ld32(NV_ICB_OFF_FLAGS), NV_ICB_FLAG_BARRIER), NV_ICB_OFF_FLAGS);
        } else if (clear_barrier) {
            st32(nir_iand_imm(&b, ld32(NV_ICB_OFF_FLAGS), ~NV_ICB_FLAG_BARRIER), NV_ICB_OFF_FLAGS);
        } else if (threads || groups) {
            nir_def *grid = arg(2);
            nir_def *tg = arg(3);
            st32(nir_channel(&b, grid, 0), NV_ICB_OFF_P0);
            st32(nir_channel(&b, grid, 1), NV_ICB_OFF_P1);
            st32(nir_channel(&b, grid, 2), NV_ICB_OFF_P2);
            st32(nir_channel(&b, tg, 0), NV_ICB_OFF_P3);
            st32(nir_channel(&b, tg, 1), NV_ICB_OFF_P4);
            st32(nir_channel(&b, tg, 2), NV_ICB_OFF_P5);
            const uint32_t kind = threads ? NV_ICB_CMD_DISPATCH_THREADS : NV_ICB_CMD_DISPATCH_GROUPS;
            st32(nir_imm_int(&b, kind), NV_ICB_OFF_CMD_TYPE);
        } else if (draw) {
            st32(arg(2), NV_ICB_OFF_P0);
            st32(nir_imm_int(&b, 0), NV_ICB_OFF_P1);
            st32(arg(3), NV_ICB_OFF_P2);
            st32(arg(4), NV_ICB_OFF_P3);
            st32(arg(5), NV_ICB_OFF_P4);
            st32(nir_imm_int(&b, 0), NV_ICB_OFF_P5);
            st32(arg(6), NV_ICB_OFF_P6);
            st32(nir_imm_int(&b, NV_ICB_CMD_DRAW), NV_ICB_OFF_CMD_TYPE);
        } else if (draw_indexed) {
            st32(arg(2), NV_ICB_OFF_P0);
            st32(nir_imm_int(&b, is16 ? 0 : 1), NV_ICB_OFF_P1);
            st32(arg(3), NV_ICB_OFF_P2);
            st32(nir_imm_int(&b, 0), NV_ICB_OFF_P3);
            st64(arg(4), NV_ICB_OFF_INDEX_VA);
            st64(nir_imm_int64(&b, uint64_t {1} << 32), NV_ICB_OFF_INDEX_SIZE);
            st32(arg(5), NV_ICB_OFF_P4);
            st32(arg(6), NV_ICB_OFF_P5);
            st32(arg(7), NV_ICB_OFF_P6);
            st32(nir_imm_int(&b, NV_ICB_CMD_DRAW_INDEXED), NV_ICB_OFF_CMD_TYPE);
        } else if (patch) {
            const unsigned extra = indexed ? 1 : 0;
            auto *patches = arg(5);
            auto *points = indexed ? arg(6) : nir_imm_int64(&b, 0);
            auto *factors = arg(8 + extra);
            auto *stride = arg(9 + extra);
            auto *scale = nir_f2f32(&b, nir_f2f16_rtne(&b, arg(10 + extra)));
            auto *factor_bytes = icb_buffer_bytes(inst.operands[9 + extra], factors);
            auto *patch_count = nir_ushr_imm(&b, icb_buffer_bytes(inst.operands[6], patches), 2);
            auto *point_bytes = indexed ? icb_buffer_bytes(inst.operands[7], points) : nir_imm_int(&b, 0);

            auto *aligned = nir_ior(&b, nir_ior(&b, factors, patches), nir_u2u64(&b, stride));
            auto *accept = nir_ieq_imm(&b, nir_iand_imm(&b, aligned, alignof(uint32_t) - 1), 0);
            auto require = [&](nir_def *condition) { accept = nir_iand(&b, accept, condition); };
            require(nir_ine_imm(&b, factor_bytes, 0));
            require(nir_ult_imm(&b, arg(2), NVAIR_MAX_PATCH_POINTS + 1));
            if (indexed)
                require(nir_ine_imm(&b, point_bytes, 0));
            auto *patch_end = nir_iadd(&b, nir_u2u64(&b, arg(3)), nir_u2u64(&b, arg(4)));
            require(nir_ior(&b, nir_ieq_imm(&b, patches, 0), nir_uge(&b, nir_u2u64(&b, patch_count), patch_end)));

            st32(arg(2), NV_ICB_OFF_P1);
            st32(arg(3), NV_ICB_OFF_P2);
            st32(arg(4), NV_ICB_OFF_P3);
            st32(arg(6 + extra), NV_ICB_OFF_P4);
            st32(arg(7 + extra), NV_ICB_OFF_P6);
            st64(factors, NV_ICB_OFF_PATCH + offsetof(NVAirPatchDraw, factors));
            st64(patches, NV_ICB_OFF_PATCH + offsetof(NVAirPatchDraw, patches));
            st64(points, NV_ICB_OFF_PATCH + offsetof(NVAirPatchDraw, points));
            st32(factor_bytes, NV_ICB_OFF_PATCH + offsetof(NVAirPatchDraw, factor_bytes));
            st32(patch_count, NV_ICB_OFF_PATCH + offsetof(NVAirPatchDraw, patch_count));
            st32(point_bytes, NV_ICB_OFF_PATCH + offsetof(NVAirPatchDraw, point_count));
            st32(stride, NV_ICB_OFF_PATCH + offsetof(NVAirPatchDraw, instance_stride));
            st32(scale, NV_ICB_OFF_PATCH + offsetof(NVAirPatchDraw, scale));
            st32(nir_ior_imm(&b, ld32(NV_ICB_OFF_FLAGS), NV_ICB_FLAG_HAS_PATCH_SCALE), NV_ICB_OFF_FLAGS);
            auto *kind = nir_imm_int(&b, indexed ? NV_ICB_CMD_PATCH_INDEXED : NV_ICB_CMD_PATCH);
            st32(nir_bcsel(&b, accept, kind, nir_imm_int(&b, NV_ICB_CMD_NONE)), NV_ICB_OFF_CMD_TYPE);
        }
        if (allowed) {
            nir_push_else(&b, nullptr);
            st32(nir_imm_int(&b, NV_ICB_CMD_REJECTED), NV_ICB_OFF_CMD_TYPE);
            nir_pop_if(&b, nullptr);
        }
        if (!reset)
            nir_pop_if(&b, nullptr);
        nir_pop_if(&b, nullptr);
        nir_pop_if(&b, nullptr);
        return;
    }

    // Function constant & uniformity / compiler hint intrinsics
    if (cname.find("air.get_function_constant") == 0 && inst.operands.size() >= 2) {
        const AirValue *iv = get_value(mod, &fn, inst.operands[1]);
        const uint32_t fc_idx = (iv && iv->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(iv->int_val) : 0u;
        bind_val(inst.result_val, lookup_function_constant(fc_idx, inst.type_id));
        return;
    }
    if (cname.starts_with("air.is_function_constant_defined")) {
        bind_val(inst.result_val, function_constant_defined(inst, defined_func_const_globals));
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
    const bool memset_call = cname.starts_with("llvm.memset.");
    const bool move = cname.find("llvm.memmove.") == 0;
    if (memset_call || move || cname.find("llvm.memcpy.") == 0) {
        lower_memory_call(inst, memset_call, move);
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
            res = convert_float_width(src, f_dst_bits);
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

    constexpr std::string_view quad_fill = "air.quad_shuffle_and_fill_";
    constexpr std::string_view simd_fill = "air.simd_shuffle_and_fill_";
    if (cname.starts_with(quad_fill) || cname.starts_with(simd_fill)) {
        const bool quad = cname.starts_with(quad_fill);
        const auto op = std::string_view(cname).substr(quad ? quad_fill.size() : simd_fill.size());
        if (!valid_shuffle_fill(mod, fn, inst, op, quad)) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "Invalid shuffle-and-fill intrinsic: " + cname;
            return;
        }
        nir_def *delta = nir_u2u32(&b, arg(2));
        nir_def *width = nir_u2u32(&b, arg(3));
        nir_def *lane = nir_load_subgroup_invocation(&b);
        if (quad)
            lane = nir_iand_imm(&b, lane, kQuadSize - 1);
        // Metal partitions each group into power-of-two vectors. Only wrapped lanes read the fill input.
        nir_def *mask = nir_iadd_imm(&b, width, -1);
        nir_def *pos = nir_iand(&b, lane, mask);
        nir_def *shifted = op.starts_with("down.") ? nir_iadd(&b, pos, delta) : nir_isub(&b, pos, delta);
        nir_def *source = nir_iadd(&b, nir_isub(&b, lane, pos), nir_iand(&b, shifted, mask));
        auto shuffle = quad ? nir_intrinsic_quad_broadcast : nir_intrinsic_shuffle;
        nir_def *data = emit_shuffle(&b, shuffle, arg(0), source);
        nir_def *fill = emit_shuffle(&b, shuffle, arg(1), source);
        bind_val(inst.result_val, nir_bcsel(&b, nir_ult(&b, shifted, width), data, fill));
        return;
    }

    constexpr std::string_view quad_prefix = "air.quad_", simd_prefix = "air.simd_";
    const bool quad = cname.starts_with(quad_prefix);
    if (quad || cname.starts_with(simd_prefix)) {
        const auto name = std::string_view(cname).substr(quad ? quad_prefix.size() : simd_prefix.size());
        if (auto *result = lower_collective(inst, name, quad))
            bind_val(inst.result_val, result);
        else {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "Invalid group intrinsic: " + cname;
        }
        return;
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
        const bool load = cname.find(".load.") != std::string::npos;
        if (load ? !check_memory_access(inst.operands[1], false) : !check_call_output(inst, 1))
            return;
        uint32_t aspace = get_ptr_space(inst.operands[1]);
        if (aspace != kAddrSpaceObjectPayload && cname.find(".local.") != std::string::npos) {
            aspace = kAddrSpaceThreadgroup;
        }
        const bool is_32 = (aspace == kAddrSpaceThreadgroup || aspace == kAddrSpaceObjectPayload);
        nir_def *ptr = coerce_bits(&b, arg(0), is_32 ? 32 : 64, false);
        auto atomic_guard = [&](unsigned bits) {
            return aspace == kAddrSpaceThreadgroup ? begin_shared(inst.operands[1], ptr, std::max(1u, bits / 8u), true)
                                                   : nullptr;
        };
        if (load) {
            const unsigned bits = scalar_bit_size(mod, inst.type_id);
            const uint32_t align =
                std::min<uint32_t>(std::max<uint32_t>(1u, bits / 8u), get_ptr_max_align(inst.operands[1]));
            auto *guard = atomic_guard(bits);
            nir_def *v = (aspace == kAddrSpaceObjectPayload) ? emit_load_task_payload(&b, 1, bits, ptr, align)
                         : (aspace == kAddrSpaceThreadgroup)
                             ? emit_load_shared(&b, 1, bits, ptr, align, true)
                             : emit_load_global(&b, 1, bits, ptr, align, false, ACCESS_ATOMIC);
            bind_val(inst.result_val, end_shared(guard, v));
            return;
        }
        if (cname.find(".store.") != std::string::npos && inst.operands.size() >= 3) {
            nir_def *v = arg(1);
            const uint32_t align =
                std::min<uint32_t>(std::max<uint32_t>(1u, v->bit_size / 8u), get_ptr_max_align(inst.operands[1]));
            if (aspace == kAddrSpaceObjectPayload)
                emit_store_task_payload(&b, v, ptr, align);
            else if (aspace == kAddrSpaceThreadgroup) {
                auto *guard = atomic_guard(v->bit_size);
                emit_store_shared(&b, v, ptr, align, true);
                end_shared(guard);
            } else
                emit_store_global(&b, v, ptr, align, ACCESS_ATOMIC);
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
                if (!check_call_output(inst, 2))
                    return;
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
                    auto *addr = coerce_bits(&b, get_val(exp_vid), 32, false);
                    auto *read = begin_shared(exp_vid, addr, ebits / 8u);
                    exp_val = end_shared(read, emit_load_shared(&b, 1, ebits, addr, ealign));
                } else if (exp_as == kAddrSpaceObjectPayload) {
                    exp_val =
                        emit_load_task_payload(&b, 1, ebits, coerce_bits(&b, get_val(exp_vid), 32, false), ealign);
                } else if (exp_as == kAddrSpacePrivate) {
                    exp_val = emit_load_scratch(&b, 1, ebits, coerce_bits(&b, get_val(exp_vid), 32, false), ealign);
                } else {
                    exp_val =
                        emit_load_global(&b, 1, ebits, coerce_bits(&b, get_val(exp_vid), 64, false), ealign, false);
                }
                auto *guard = atomic_guard(ebits);
                nir_def *oldv = end_shared(guard, emit_atomic_cmpxchg_space(&b, aspace, ptr, exp_val, desired));
                nir_def *succeeded = nir_ieq(&b, oldv, exp_val);
                if (guard)
                    succeeded = nir_iand(&b, guard->condition.ssa, succeeded);
                // Only write back *expected = oldv on CAS failure per Metal/C++ atomic semantics.
                nir_push_if(&b, nir_inot(&b, succeeded));
                if (exp_deref) {
                    const unsigned dbits = glsl_get_bit_size(exp_deref->type);
                    nir_store_deref(&b, exp_deref, coerce_bits(&b, oldv, dbits, false), 1u);
                } else if (exp_as == kAddrSpaceThreadgroup) {
                    auto *addr = coerce_bits(&b, get_val(exp_vid), 32, false);
                    auto *write = begin_shared(exp_vid, addr, ebits / 8u);
                    emit_store_shared(&b, oldv, addr, ealign);
                    end_shared(write);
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
            auto *guard = atomic_guard(desired->bit_size);
            nir_def *oldv = end_shared(guard, emit_atomic_cmpxchg_space(&b, aspace, ptr, arg(1), desired));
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
        auto *guard = atomic_guard(rhs->bit_size);
        nir_def *oldv = end_shared(guard, emit_atomic_op_space(&b, aspace, aop, ptr, rhs, target_sm));
        if (inst.result_val != kInvalidId) {
            bind_val(inst.result_val, oldv);
        }
        return;
    }

    if (cname.starts_with("air.dfd") ||
        cname.starts_with("air.fwidth") ||
        cname.starts_with("air.ddx") ||
        cname.starts_with("air.ddy")) {
        const auto *operand = inst.operands.size() == 2 ? get_value(mod, &fn, inst.operands[1]) : nullptr;
        const unsigned bits = scalar_bit_size(mod, inst.type_id);
        const unsigned lanes = value_num_components(mod, inst.type_id);
        const auto suffix = (lanes == 1 ? "." : ".v" + std::to_string(lanes)) + std::string("f") + std::to_string(bits);
        const auto name = std::string_view(cname).substr(4);
        const auto op = name.substr(0, name.find('.'));
        const bool fine = op.ends_with("_fine");
        const auto base = fine ? op.substr(0, op.size() - std::string_view("_fine").size()) : op;
        const bool dx = base == "dfdx" || base == "ddx";
        const bool dy = base == "dfdy" || base == "ddy";
        if (ep.stage != NVAIR_STAGE_FRAGMENT ||
            !operand ||
            operand->type_id != inst.type_id ||
            !is_float_type(mod, inst.type_id) ||
            (bits != 16 && bits != 32) ||
            lanes > 4 ||
            name.substr(op.size()) != suffix ||
            (!dx && !dy && base != "fwidth")) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "Unsupported derivative " + cname;
            return;
        }
        const auto saved = b.fp_math_ctrl;
        b.fp_math_ctrl = air_fmf_to_nir_fp_ctrl(inst.fast_math);
        auto *x = convert_float_width(arg(0), 32);
        auto *u = dy ? nullptr : fine ? nir_ddx_fine(&b, x) : nir_ddx(&b, x);
        auto *v = dx ? nullptr : fine ? nir_ddy_fine(&b, x) : nir_ddy(&b, x);
        auto *d = dx ? u : dy ? v : nir_fadd(&b, nir_fabs(&b, u), nir_fabs(&b, v));
        bind_val(inst.result_val, convert_float_width(d, bits));
        b.fp_math_ctrl = saved;
        return;
    }

    lower_math_call(inst, cname);
}

static nir_def *pack_rg11b10f(nir_builder *b, nir_def *rgb) {
    static constexpr unsigned widths[] {11, 11, 10};
    static constexpr unsigned halfMagnitudeBits = 15;
    static constexpr unsigned exponentBits = 5;
    auto *bits = nir_imm_ivec3(b, widths[0], widths[1], widths[2]);
    auto *shift = nir_isub_imm(b, halfMagnitudeBits, bits);
    auto *inf = nir_ishl(b, nir_imm_int(b, (1u << exponentBits) - 1), nir_iadd_imm(b, bits, -exponentBits));

    // Truncating to half retains the guard bit even for subnormals. Round once at the destination width.
    auto *positive = nir_imax(b, rgb, nir_imm_int(b, 0));
    auto *half = nir_u2u32(b, nir_f2f16_rtz(b, positive));
    auto *bias = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1));
    auto *rounded = nir_ushr(b, nir_iadd(b, half, bias), shift);
    auto *finite = nir_umin(b, rounded, nir_iadd_imm(b, inf, -1));
    auto *value = nir_bcsel(b, nir_feq(b, rgb, nir_imm_float(b, INFINITY)), inf, finite);
    value = nir_bcsel(b, nir_fneu(b, rgb, rgb), nir_ior_imm(b, inf, 1), value);
    return nir_format_pack_uint_unmasked(b, value, widths, std::size(widths));
}

static nir_def *scale_exponent(nir_builder *b, nir_def *x, nir_def *exponent) {
    const unsigned bits = x->bit_size;
    auto *e = nir_i2iN(b, exponent, 32);
    if (bits == 64)
        return nir_ldexp(b, x, e);

    // Scale the significand as an integer so FP32 flush-to-zero cannot discard either subnormal endpoint.
    const unsigned fraction = bits == 16 ? 10 : 23;
    const unsigned hidden = 1u << fraction;
    const unsigned sign = 1u << (bits - 1);
    const unsigned infinity = sign - hidden;
    auto *word = nir_u2uN(b, x, 32);
    auto *a = nir_iand_imm(b, word, sign - 1);
    auto *raw = nir_ushr_imm(b, a, fraction);
    auto *small = nir_ieq_imm(b, raw, 0);
    auto *shift = nir_isub_imm(b, fraction, nir_ufind_msb(b, a));
    auto *mantissa = nir_bcsel(b, small, nir_ishl(b, a, shift), nir_ior_imm(b, nir_iand_imm(b, a, hidden - 1), hidden));
    auto *biased = nir_bcsel(b, small, nir_isub_imm(b, 1, shift), raw);
    const int range = (infinity >> fraction) + fraction;
    biased = nir_iadd(b, biased, nir_iclamp(b, e, nir_imm_int(b, -range), nir_imm_int(b, range)));
    auto *normal = nir_ior(b, nir_ishl_imm(b, biased, fraction), nir_iand_imm(b, mantissa, hidden - 1));
    normal = nir_bcsel(b, nir_ige_imm(b, biased, infinity >> fraction), nir_imm_int(b, infinity), normal);

    // Round once to nearest even, including a carry into the smallest normal.
    auto *drop = nir_iclamp(b, nir_isub_imm(b, 1, biased), nir_imm_int(b, 1), nir_imm_int(b, fraction + 2));
    auto *odd = nir_iand_imm(b, nir_ushr(b, mantissa, drop), 1);
    auto *half = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, drop, -1));
    auto *rounded = nir_ushr(b, nir_iadd(b, mantissa, nir_iadd(b, nir_iadd_imm(b, half, -1), odd)), drop);
    auto *scaled = nir_bcsel(b, nir_ilt_imm(b, biased, 1), rounded, normal);
    auto *special = nir_ior(b, nir_ieq_imm(b, a, 0), nir_uge_imm(b, a, infinity));
    return nir_u2uN(b, nir_bcsel(b, special, word, nir_ior(b, scaled, nir_iand_imm(b, word, sign))), bits);
}

static nir_def *large_angle_turns(nir_builder *b, nir_def *a) {
    // Select 96 fractional bits of 2^(exponent - 23) / (2*pi). The extra leading bit keeps SHFR shifts in 0..31.
    static constexpr uint32_t inv_four_pi[] {
        0x145f306d, 0xc9c882a5, 0x3f84eafa, 0x3ea69bb8, 0x1b6c52b3, 0x27887208, 0x3fca2c75};
    auto *power = nir_iadd_imm(b, nir_ushr_imm(b, a, 23), -(127 + 23));
    auto *shift = nir_iand_imm(b, nir_inot(b, power), 31);
    nir_def *words[4];
    for (unsigned i = 0; i < 4; ++i) {
        words[i] = nir_imm_int(b, inv_four_pi[i]);
        for (unsigned j = 1; j <= 3; ++j)
            words[i] = nir_bcsel(b, nir_uge_imm(b, power, 32 * j), nir_imm_int(b, inv_four_pi[i + j]), words[i]);
    }
    auto *hi = nir_shfr(b, words[0], words[1], shift);
    auto *lo = nir_shfr(b, words[1], words[2], shift);
    auto *guard = nir_shfr(b, words[2], words[3], shift);
    auto *m = nir_ior_imm(b, nir_iand_imm(b, a, 0x7fffff), 0x800000);
    auto *ends = nir_pack_64_2x32_split(b, nir_umul_high(b, m, guard), nir_imul(b, m, hi));
    return nir_iadd(b, nir_umul_2x32_64(b, m, lo), ends);
}

static std::pair<nir_def *, nir_def *> precise_sincos(nir_builder *b, nir_def *input) {
    b->fp_math_ctrl = nir_fp_no_fast_math;
    // Static initializers require constant SSA values even for mixed-magnitude vectors.
    if (b->constant_fold_alu)
        return {nir_fsin(b, input), nir_fcos(b, input)};
    auto *x = nir_f2fN(b, input, 32);
    auto *a = nir_iand_imm(b, x, INT32_MAX);
    // Three FP32 terms of pi/2 keep cancellation inside each fused subtraction.
    auto *q = nir_fround_even(b, nir_fmul_imm(b, a, 0.63661977236758134));
    auto *r = nir_ffma(b, q, nir_imm_float(b, -0x1.921fb6p+0f), a);
    r = nir_ffma(b, q, nir_imm_float(b, 0x1.777a5cp-25f), r);
    r = nir_ffma(b, q, nir_imm_float(b, 0x1.ee59dap-50f), r);
    auto *phase = nir_fmul_imm(b, r, 0.15915494309189534);
    auto *quadrant = nir_f2u32(b, nir_fmin(b, q, nir_imm_float(b, 0x1p23f)));
    if (input->bit_size == 32) {
        auto *large = nir_iand(b, nir_fge_imm(b, a, 0x1p23f), nir_flt_imm(b, a, INFINITY));
        auto *region = nir_push_if(b, nir_bany(b, large));
        auto *turns = large_angle_turns(b, a);
        auto *top = nir_unpack_64_2x32_split_y(b, turns);
        auto *nearest = nir_ushr_imm(b, nir_iadd_imm(b, top, 1u << 29), 30);
        // The signed low 62 bits are the distance to the nearest quarter turn.
        auto *residual = nir_fmul_imm(b, nir_i2f32(b, nir_ishl_imm(b, turns, 2)), 0x1p-66f);
        auto *new_q = nir_bcsel(b, large, nearest, quadrant);
        auto *new_phase = nir_bcsel(b, large, residual, phase);
        nir_pop_if(b, region);
        quadrant = nir_if_phi(b, new_q, quadrant);
        phase = nir_if_phi(b, new_phase, phase);
    }
    auto *s = nir_fsin_normalized_2_pi(b, phase);
    auto *c = nir_fcos_normalized_2_pi(b, phase);
    auto *odd = nir_ine_imm(b, nir_iand_imm(b, quadrant, 1), 0);
    auto *sin_sign = nir_ixor(b, nir_ishl_imm(b, quadrant, 30), x);
    auto *cos_sign = nir_ishl_imm(b, nir_iadd_imm(b, quadrant, 1), 30);
    auto *sine = nir_ixor(b, nir_bcsel(b, odd, c, s), nir_iand_imm(b, sin_sign, INT32_MIN));
    auto *cosine = nir_ixor(b, nir_bcsel(b, odd, s, c), nir_iand_imm(b, cos_sign, INT32_MIN));
    sine = nir_bcsel(b, nir_flt_imm(b, a, 0x1p-13f), x, sine);
    return {nir_f2fN(b, sine, input->bit_size), nir_f2fN(b, cosine, input->bit_size)};
}

static nir_def *precise_atan2(nir_builder *b, nir_def *y, nir_def *x, bool half) {
    auto *ax = nir_iand_imm(b, x, INT32_MAX);
    auto *ay = nir_iand_imm(b, y, INT32_MAX);
    // Nonzero finite half inputs widen to normal floats with normal reciprocals.
    if (!half) {
        // Scale both operands by 2^24 when either is tiny. Decode subnormals as integers before any FTZ operation.
        auto *tiny = nir_ult_imm(b, nir_umin(b, ax, ay), 1u << 23);
        auto normalize = [&](nir_def *a) {
            auto *scaled = nir_bcsel(b,
                                     nir_ult_imm(b, a, 1u << 23),
                                     nir_fmul_imm(b, nir_u2f32(b, a), 0x1p-125f),
                                     nir_fmul_imm(b, a, 0x1p24f));
            return nir_bcsel(b, tiny, scaled, a);
        };
        ax = normalize(ax);
        ay = normalize(ay);
    }
    auto *swap = nir_flt(b, ax, ay);
    auto *num = nir_bcsel(b, swap, ax, ay);
    auto *den = nir_bcsel(b, swap, ay, ax);
    auto *one = nir_imm_float(b, 1);

    if (!half) {
        constexpr float max_den = 1.0f / std::numeric_limits<float>::min();
        auto *scale = nir_bcsel(b, nir_fgt_imm(b, den, max_den), nir_imm_float(b, 0.25f), one);
        num = nir_fmul(b, num, scale);
        den = nir_fmul(b, den, scale);
    }
    // Equal magnitudes give slope one even at infinity, except at the origin.
    auto *equal = nir_feq(b, ax, ay);
    auto *diagonal = nir_bcsel(b, nir_feq_imm(b, ax, 0), nir_imm_float(b, 0), one);
    num = nir_bcsel(b, equal, diagonal, num);
    den = nir_bcsel(b, equal, one, den);
    auto *z = nir_fdiv(b, num, den);

    // Chebyshev interpolation of (atan(z) - z) / z³ in z² on [0, 1].
    auto *t = nir_fmul(b, z, z);
    auto *p = nir_imm_float(b, -0.0023869973124f);
    for (float c : {0.0135077714079f,
                    -0.0358715389469f,
                    0.0625016944127f,
                    -0.0865688042815f,
                    0.1103376411464f,
                    -0.1427856874808f,
                    0.1999973932982f,
                    -0.3333333173306f})
        p = nir_ffma(b, p, t, nir_imm_float(b, c));
    auto *angle = nir_ffma(b, nir_fmul(b, p, t), z, z);
    angle = nir_bcsel(b, swap, nir_fsub_imm(b, M_PI_2, angle), angle);
    angle = nir_bcsel(b, nir_ilt_imm(b, x, 0), nir_fsub_imm(b, M_PI, angle), angle);
    return nir_copysign(b, angle, y);
}

static nir_def *precise_pow_magnitude(nir_builder *b, nir_def *x, nir_def *y, bool half) {
    // Integer conversion keeps the subnormal significand intact through NAK's FP32 flush-to-zero operations.
    nir_def *tiny = nullptr;
    if (!half) {
        tiny = nir_ult_imm(b, x, 1u << 23);
        x = nir_bcsel(b, tiny, nir_fmul_imm(b, nir_u2f32(b, x), 0x1p-125f), x);
    }
    // Strict multiplication preserves powr's indeterminate cases (zero times infinity).
    auto *simple = nir_fexp2(b, nir_fmul(b, nir_flog2(b, x), y));

    // Center the significand at one so log(m) = 2 atanh(q) with |q| <= 3 - 2 sqrt(2).
    auto *m = nir_frexp_sig(b, x);
    auto *adjust = nir_flt_imm(b, m, M_SQRT1_2);
    auto *e = nir_i2f32(b, nir_isub(b, nir_frexp_exp(b, x), nir_b2i32(b, adjust)));
    if (tiny)
        e = nir_bcsel(b, tiny, nir_fadd_imm(b, e, -24), e);
    m = nir_bcsel(b, adjust, nir_fadd(b, m, m), m);
    auto *d = nir_fadd_imm(b, m, -1);
    auto *r = nir_frcp(b, nir_fadd_imm(b, m, 1));
    auto *q = nir_fmul(b, d, r);
    auto *residual = nir_ffma(b, nir_fneg(b, q), d, nir_fsub(b, d, nir_fadd(b, q, q)));
    auto *t = nir_fmul(b, q, q);
    constexpr float k = 2 * M_LOG2E;
    auto *p = nir_imm_float(b, k / 15);
    for (int i : {13, 11, 9, 7, 5})
        p = nir_ffma(b, p, t, nir_imm_float(b, k / i));

    // Keep the low part of log2(x) until the integral exponent is removed to avoid magnifying rounding error.
    auto *hi = nir_ffma(b, q, nir_imm_float(b, k), e);
    auto *lo = nir_ffma(b, q, nir_imm_float(b, k), nir_fsub(b, e, hi));
    // Split the cubic term so its rounding error cannot move a power across the FP32 overflow midpoint.
    constexpr float cubic = 2 * M_LOG2E / 3;
    auto *tail = nir_fmul_imm(b, t, cubic);
    auto *rem = nir_ffma(b, t, nir_imm_float(b, cubic), nir_fneg(b, tail));
    rem = nir_ffma(b, nir_ffma(b, q, q, nir_fneg(b, t)), nir_imm_float(b, cubic), rem);
    rem = nir_ffma(b, t, nir_ffma(b, t, p, nir_imm_float(b, 2 * M_LOG2E / 3 - cubic)), rem);
    auto *sum = nir_ffma(b, q, tail, hi);
    lo = nir_fadd(b, lo, nir_ffma(b, q, tail, nir_fsub(b, hi, sum)));
    hi = sum;
    // Propagate the division residual through atanh'(q) before multiplying by a large exponent.
    auto *dq = nir_fmul(b, residual, r);
    auto *correction = nir_fmul(b, nir_fmul_imm(b, dq, k), nir_frcp(b, nir_fsub_imm(b, 1, t)));
    lo = nir_fadd(b, lo, nir_ffma(b, q, nir_fadd_imm(b, rem, 2 * M_LOG2E - k), correction));
    auto *whole = nir_fclamp(b,
                             nir_fround_even(b, nir_fmul(b, y, hi)),
                             nir_imm_float(b, std::numeric_limits<float>::min_exponent - 1),
                             nir_imm_float(b, std::numeric_limits<float>::max_exponent));
    auto *frac = nir_ffma(b, y, lo, nir_ffma(b, y, hi, nir_fneg(b, whole)));
    // Keep the small remainder around 2^128 and defer the last factor of two until after rounding.
    auto *high = nir_feq_imm(b, whole, std::numeric_limits<float>::max_exponent);
    auto *scale = nir_fexp2(b, nir_fsub(b, whole, nir_b2f32(b, high)));
    auto *mantissa = nir_fexp2(b, frac);
    if (!half) {
        // MUFU.EX2 can round a near-unity result up to one. Here the quadratic term is below 2^-34.
        auto *near = nir_flt_imm(b, nir_fabs(b, frac), 0x1p-16f);
        mantissa = nir_bcsel(b, near, nir_ffma(b, frac, nir_imm_float(b, M_LN2), nir_imm_float(b, 1)), mantissa);
    }
    auto *value = nir_fmul(b, scale, nir_bcsel(b, high, nir_fadd(b, mantissa, mantissa), mantissa));
    if (half) {
        // A rounded float at half the least binary16 subnormal loses which side of the tie it was on.
        auto *tie = nir_iand(b, nir_feq_imm(b, whole, -25.0f), nir_fgt_imm(b, frac, 0));
        value = nir_bcsel(b, tie, nir_imm_float(b, 0x1p-24f), value);
    }
    auto *regular = nir_iand(b, nir_fgt_imm(b, x, 0), nir_iand(b, nir_fisfinite(b, x), nir_fisfinite(b, y)));
    return nir_bcsel(b, regular, value, simple);
}

static nir_def *precise_pow(nir_builder *b, nir_def *x, nir_def *y, bool powr) {
    const unsigned bits = x->bit_size;
    x = nir_f2f32(b, x);
    y = nir_f2f32(b, y);
    auto *ax = nir_iand_imm(b, x, INT32_MAX);
    if (bits == 32) {
        // Any finite nonzero base raised to a subnormal exponent rounds to unit magnitude. Preserve its sign at zero.
        auto *ay = nir_iand_imm(b, y, INT32_MAX);
        auto *tiny = nir_ult_imm(b, nir_iadd_imm(b, ay, -1), (1u << 23) - 1);
        y = nir_bcsel(b, tiny, nir_copysign(b, nir_imm_float(b, std::numeric_limits<float>::min()), y), y);
    }
    auto *value = precise_pow_magnitude(b, ax, y, bits == 16);
    // A log/exp round trip can overflow at FLT_MAX even for the identity exponent.
    value = nir_bcsel(b, nir_feq_imm(b, y, 1), ax, value);
    auto *invalid = nir_iand(b, nir_ilt_imm(b, x, 0), nir_ine_imm(b, ax, 0));
    if (!powr) {
        // Test parity in floating point, including exponents outside the integer conversion range.
        auto *integer = nir_feq(b, y, nir_ftrunc(b, y));
        auto *half_y = nir_fmul_imm(b, y, 0.5);
        auto *odd = nir_iand(b, integer, nir_fneu(b, half_y, nir_ftrunc(b, half_y)));
        value = nir_bcsel(b, odd, nir_copysign(b, value, x), value);
        invalid = nir_iand(b, invalid, nir_iand(b, nir_fisfinite(b, x), nir_inot(b, integer)));
        auto *unit = nir_ior(b, nir_feq_imm(b, y, 0), nir_feq_imm(b, x, 1));
        auto *limit = nir_iand(b, nir_feq_imm(b, ax, 1), nir_feq_imm(b, nir_fabs(b, y), INFINITY));
        value = nir_bcsel(b, nir_ior(b, unit, limit), nir_imm_float(b, 1), value);
    }
    return nir_f2fN(b, nir_bcsel(b, invalid, nir_imm_float(b, NAN), value), bits);
}

void AirToNirConverter::lower_math_call(const AirInst &inst, const std::string &cname) {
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
    const bool is_fast_call =
        is_fast_prefix || (!is_precise_prefix && ((inst.fast_math & (Fast | AllowReciprocal)) != 0u));
    // Relaxed MSL marks even precise functions arcp.
    const bool precise = !is_fast_prefix &&
                         (is_precise_prefix || !(inst.fast_math & Fast)) &&
                         (m.ends_with("f16") || m.ends_with("f32"));
    if (is_precise_prefix) {
        b.fp_math_ctrl = nir_fp_no_fast_math;
    } else if (native) {
        b.fp_math_ctrl = nir_fp_fast_math;
    } else {
        // air.fast_ selects an approximation. Only the call flags permit discarding infinities and NaNs.
        b.fp_math_ctrl = air_fmf_to_nir_fp_ctrl(inst.fast_math);
    }

    {
        auto arg = [&](size_t idx) -> nir_def * {
            if (1 + idx >= inst.operands.size())
                return nir_imm_int(&b, 0);
            const auto id = inst.operands[1 + idx];
            auto *v = get_val(id);
            const auto *operand = get_value(mod, &fn, id);
            return operand && is_bfloat_type(operand->type_id) && v->bit_size == 16u ? bf16_to_f32(v) : v;
        };

        nir_def *res = nullptr;
        if (m.find("divide.") == 0) {
            res = divide(arg(0), arg(1), is_fast_call);
        } else if (m.find("recip.") == 0) {
            nir_def *x = arg(0);
            res = divide(nir_imm_floatN_t(&b, 1.0, x->bit_size), x, is_fast_call);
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
            res = nir_frsq(&b, arg(0));
        } else if (m.find("sqrt.") == 0) {
            res = nir_fsqrt(&b, arg(0));
        } else if (inst.type_id < mod.types.size() && (m.starts_with("sincos.") || m.starts_with("sincospi."))) {
            const bool pi = m.starts_with("sincospi.");
            const unsigned bits = scalar_bit_size(mod, inst.type_id);
            const unsigned lanes = value_num_components(mod, inst.type_id);
            const auto *input = inst.operands.size() == 3u ? get_value(mod, &fn, inst.operands[1]) : nullptr;
            const auto *out = input ? get_value(mod, &fn, inst.operands[2]) : nullptr;
            const auto &type = mod.types[inst.type_id];
            const auto elem = type.kind == TypeKind::Vector ? type.elem_type : inst.type_id;
            const auto *ptr = out && out->type_id < mod.types.size() ? &mod.types[out->type_id] : nullptr;
            const std::string suffix = (lanes > 1 ? "v" + std::to_string(lanes) : "") + "f" + std::to_string(bits);
            if (ptr &&
                (ptr->kind == TypeKind::OpaquePointer ||
                 (ptr->kind == TypeKind::Pointer && ptr->elem_type == inst.type_id)) &&
                input->type_id == inst.type_id &&
                elem < mod.types.size() &&
                ((bits == 16u && mod.types[elem].kind == TypeKind::Half) ||
                 (bits == 32u && mod.types[elem].kind == TypeKind::Float)) &&
                lanes >= 1u &&
                lanes <= 4u &&
                m == (pi ? "sincospi." : "sincos.") + suffix) {
                const uint32_t dst = inst.operands[2];
                const uint32_t space = get_ptr_space(dst);
                if ((space == kAddrSpacePrivate || space == kAddrSpaceDevice || space == kAddrSpaceThreadgroup) &&
                    check_call_output(inst, 2)) {
                    auto *angle = arg(0);
                    nir_def *x = nir_f2fN(&b, angle, 32);
                    nir_def *sign = nullptr;
                    nir_def *phase = nullptr;
                    if (pi) {
                        // Fold in half-turns before scaling so large integers and half-integers stay exact.
                        auto *a = nir_fabs(&b, x);
                        auto *turns = nir_fround_even(&b, nir_fmul_imm(&b, a, 0.5));
                        auto *r = nir_fsub(&b, a, nir_fmul_imm(&b, turns, 2.0));
                        sign = nir_iand_imm(&b, nir_ixor(&b, x, r), INT32_MIN);
                        phase = nir_fabs(&b, r);
                        auto *fold = nir_bcsel(&b, nir_fgt_imm(&b, phase, 0.5), nir_fsub_imm(&b, 1.0, phase), phase);
                        x = nir_fmul_imm(&b, fold, 3.14159265358979323846);
                    }
                    auto [sine, cosine] =
                        precise && !pi ? precise_sincos(&b, angle) : std::pair {nir_fsin(&b, x), nir_fcos(&b, x)};
                    if (pi) {
                        sine = nir_ixor(&b, sine, sign);
                        cosine = nir_bcsel(&b, nir_fgt_imm(&b, phase, 0.5), nir_fneg(&b, cosine), cosine);
                        cosine =
                            nir_bcsel(&b, nir_feq(&b, phase, nir_imm_float(&b, 0.5)), nir_imm_float(&b, 0), cosine);
                    }
                    res = nir_f2fN(&b, sine, bits);
                    store_value(dst, nir_f2fN(&b, cosine, bits));
                }
            }
        } else if (m.find("sinpi.") == 0) {
            res = nir_fsin(&b, nir_fmul_imm(&b, arg(0), 3.14159265358979323846));
        } else if (m.find("cospi.") == 0) {
            res = nir_fcos(&b, nir_fmul_imm(&b, arg(0), 3.14159265358979323846));
        } else if (m.find("tanpi.") == 0) {
            nir_def *x = nir_fmul_imm(&b, arg(0), 3.14159265358979323846);
            res = divide(nir_fsin(&b, x), nir_fcos(&b, x));
        } else if (m.find("sin.") == 0) {
            res = precise ? precise_sincos(&b, arg(0)).first : nir_fsin(&b, arg(0));
        } else if (m.find("cos.") == 0) {
            res = precise ? precise_sincos(&b, arg(0)).second : nir_fcos(&b, arg(0));
        } else if (m.find("tan.") == 0) {
            nir_def *x = arg(0);
            res = divide(nir_fsin(&b, x), nir_fcos(&b, x));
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
                nir_def *a = build_atan1(divide(y, safe_x));
                nir_def *x_neg = nir_flt(&b, x, zero);
                nir_def *y_neg = nir_flt(&b, y, zero);
                nir_def *adj = nir_bcsel(&b, y_neg, nir_fsub(&b, a, pi), nir_fadd(&b, a, pi));
                nir_def *nz = nir_bcsel(&b, x_neg, adj, a);
                nir_def *z_res =
                    nir_bcsel(&b, nir_flt(&b, zero, y), half_pi, nir_bcsel(&b, y_neg, nir_fneg(&b, half_pi), zero));
                return nir_bcsel(&b, x_zero, z_res, nz);
            };
            if (precise) {
                b.fp_math_ctrl = nir_fp_no_fast_math;
                auto *input = arg(0);
                auto *y = convert_float_width(input, 32);
                auto *x = nir_imm_float(&b, 1);
                if (m.starts_with("atan2.")) {
                    x = convert_float_width(arg(1), 32);
                } else if (!m.starts_with("atan.")) {
                    x = nir_fsqrt(&b, nir_ffma(&b, nir_fneg(&b, y), y, x));
                    if (m.starts_with("acos."))
                        std::swap(x, y);
                }
                res = convert_float_width(precise_atan2(&b, y, x, input->bit_size == 16), input->bit_size);
            } else if (m.find("atan2.") == 0) {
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
            auto *input = arg(0);
            auto *x = input->bit_size == 16 ? nir_f2f32(&b, input) : input;
            nir_def *ax = nir_fabs(&b, x);
            nir_def *one = nir_imm_floatN_t(&b, 1.0, x->bit_size);
            nir_def *ln = nir_fmul_imm(
                &b, nir_flog2(&b, nir_fadd(&b, ax, nir_fsqrt(&b, nir_ffma(&b, ax, ax, one)))), 0.6931471805599453);
            res = nir_bcsel(&b, nir_flt_imm(&b, x, 0.0), nir_fneg(&b, ln), ln);
            if (input->bit_size == 16)
                res = nir_f2f16(&b, nir_bcsel(&b, nir_flt_imm(&b, ax, 0x1p-5f), x, res));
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
                &b, nir_flog2(&b, divide(nir_fadd(&b, one, x), nir_fsub(&b, one, x))), 0.34657359027997264);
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
            res = divide(nir_fsub(&b, e2x, one), nir_fadd(&b, e2x, one));
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("sinh.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            nir_def *positive = nir_fexp2(&b, nir_fmul_imm(&b, x, 1.4426950408889634));
            nir_def *negative = nir_fexp2(&b, nir_fmul_imm(&b, nir_fneg(&b, x), 1.4426950408889634));
            res = nir_fmul_imm(&b, nir_fsub(&b, positive, negative), 0.5);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("cosh.") == 0) {
            nir_def *orig = arg(0);
            const bool f16 = (orig->bit_size == 16u);
            nir_def *x = f16 ? nir_f2f32(&b, orig) : orig;
            nir_def *positive = nir_fexp2(&b, nir_fmul_imm(&b, x, 1.4426950408889634));
            nir_def *negative = nir_fexp2(&b, nir_fmul_imm(&b, nir_fneg(&b, x), 1.4426950408889634));
            res = nir_fmul_imm(&b, nir_fadd(&b, positive, negative), 0.5);
            if (f16)
                res = nir_f2f16(&b, res);
        } else if (m.find("fmod.") == 0) {
            nir_def *x = arg(0), *y = arg(1);
            res = nir_fsub(&b, x, nir_fmul(&b, y, nir_ftrunc(&b, divide(x, y))));
        } else if (m.find("copysign.") == 0) {
            nir_def *x = arg(0), *y = arg(1);
            const unsigned bs = x->bit_size;
            const unsigned width = bs == 16 || bs == 64 ? bs : 32;
            const uint64_t sign_bit = uint64_t {1} << (width - 1);
            res = nir_ior(&b,
                          nir_iand(&b, x, nir_imm_intN_t(&b, static_cast<int64_t>(~sign_bit), bs)),
                          nir_iand(&b, y, nir_imm_intN_t(&b, static_cast<int64_t>(sign_bit), bs)));
        } else if (m.find("ldexp.") == 0) {
            res = scale_exponent(&b, arg(0), arg(1));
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
        } else if (m.find("fshl.") == 0 || m.find("fshr.") == 0 || m.find("rotate.") == 0) {
            const bool rotate = m.find("rotate.") == 0;
            const bool right = m.find("fshr.") == 0;
            nir_def *hi = arg(0), *lo = rotate ? hi : arg(1);
            const unsigned bits = hi->bit_size;
            auto *amount = coerce_bits(&b, arg(rotate ? 1 : 2), 32, false);
            if (bits == 32 &&
                amount->num_components == 1 &&
                nir_src_is_const(nir_src_for_ssa(amount)) &&
                nir_src_as_uint(nir_src_for_ssa(amount)) % bits == 0) {
                res = right ? lo : hi;
            } else if (bits == 32 && right) {
                res = nir_shfr(&b, hi, lo, amount);
            } else if (bits == 32 && hi == lo) {
                res = nir_urol(&b, hi, amount);
            } else {
                auto *sh = nir_iand_imm(&b, amount, bits - 1u);
                auto *inv = nir_isub(&b, nir_imm_int(&b, bits), sh);
                // SHF wraps its shift count. A zero left shift selects the high word.
                auto *value = bits == 32
                                  ? nir_shfr(&b, hi, lo, inv)
                                  : nir_ior(&b, nir_ishl(&b, hi, right ? inv : sh), nir_ushr(&b, lo, right ? sh : inv));
                res = nir_bcsel(&b, nir_ieq_imm(&b, sh, 0), right ? lo : hi, value);
            }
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
            if (precise) {
                b.fp_math_ctrl = nir_fp_no_fast_math;
                res = precise_pow(&b, arg(0), arg(1), m.starts_with("powr."));
            } else {
                res = nir_fpow(&b, arg(0), arg(1));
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
        } else if (const auto op = std::string_view(m).substr(0, m.rfind('.')); op == "pack.unorm.rgb9e5" ||
                                                                                op == "unpack.unorm.rgb9e5" ||
                                                                                op == "pack.unorm.rg11b10f" ||
                                                                                op == "unpack.unorm.rg11b10f") {
            const bool unpack = m.starts_with("unpack.");
            const auto *input = inst.operands.size() == 2 ? get_value(mod, &fn, inst.operands[1]) : nullptr;
            const auto src = input ? input->type_id : kInvalidId;
            const auto word = unpack ? src : inst.type_id;
            const auto rgb = unpack ? inst.type_id : src;
            const auto elem = rgb < mod.types.size() ? mod.types[rgb].elem_type : kInvalidId;
            const auto suffix = std::string_view(m).substr(op.size());
            if (word < mod.types.size() &&
                mod.types[word].kind == TypeKind::Integer &&
                mod.types[word].bit_width == 32 &&
                elem < mod.types.size() &&
                mod.types[rgb].kind == TypeKind::Vector &&
                mod.types[rgb].num_elems == 3 &&
                ((suffix == ".v3f16" && mod.types[elem].kind == TypeKind::Half) ||
                 (suffix == ".v3f32" && mod.types[elem].kind == TypeKind::Float))) {
                // AIR spells both floating-point pixel formats "unorm".
                b.fp_math_ctrl = nir_fp_no_fast_math;
                const bool shared = op.ends_with(".rgb9e5");
                if (unpack) {
                    auto *v = shared ? nir_format_unpack_r9g9b9e5(&b, arg(0)) : nir_format_unpack_11f11f10f(&b, arg(0));
                    res = convert_float_width(v, scalar_bit_size(mod, rgb));
                } else {
                    auto *v = convert_float_width(arg(0), 32);
                    res = shared ? nir_format_pack_r9g9b9e5(&b, v) : pack_rg11b10f(&b, v);
                }
            }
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
                cl = nir_bcsel(&b, nir_feq(&b, c, c), cl, nir_imm_float(&b, 0.0f));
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
