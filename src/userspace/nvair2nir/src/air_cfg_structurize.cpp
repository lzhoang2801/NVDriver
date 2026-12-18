//
// air_cfg_structurize.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

namespace nvair {

void AirToNirConverter::emit_phi_edge_copies(uint32_t from_bb, uint32_t to_bb) {
    if (to_bb >= fn.blocks.size()) {
        return;
    }
    struct PendingCopy {
        uint32_t phi_val;
        nir_def *src_def = nullptr;
        AggValue src_agg;
        bool is_agg = false;
    };
    std::vector<PendingCopy> copies;
    for (uint32_t ii : fn.blocks[to_bb].insts) {
        const AirInst &inst = fn.insts[ii];
        if (inst.op != InstOp::Phi) {
            break;
        }
        for (size_t k = 0; k < inst.phi_bbs.size() && k < inst.operands.size(); ++k) {
            if (inst.phi_bbs[k] == from_bb) {
                PendingCopy pc;
                pc.phi_val = inst.result_val;
                if (cross_agg_vars.count(inst.result_val)) {
                    pc.is_agg = true;
                    pc.src_agg = get_agg_val(inst.operands[k]);
                } else {
                    pc.src_def = get_val(inst.operands[k]);
                }
                copies.push_back(std::move(pc));
                break;
            }
        }
    }
    for (const auto &c : copies) {
        if (c.is_agg) {
            auto ait = cross_agg_vars.find(c.phi_val);
            if (ait != cross_agg_vars.end()) {
                for (size_t fi = 0; fi < c.src_agg.fields.size() && fi < ait->second.size(); ++fi) {
                    store_var_typed(&b, ait->second[fi], c.src_agg.fields[fi]);
                }
                if (!c.src_agg.meta.empty()) {
                    cross_agg_meta[c.phi_val] = c.src_agg.meta;
                }
            }
        } else {
            auto vit = cross_vars.find(c.phi_val);
            if (vit != cross_vars.end()) {
                store_var_typed(&b, vit->second, c.src_def);
            }
        }
    }
}

void AirToNirConverter::emit_block_body(uint32_t bi, nir_variable *pc_var, nir_variable *done_var) {
    ssa_map.clear();
    agg_map.clear();
    const AirBasicBlock &bb = fn.blocks[bi];
    for (uint32_t ii : bb.insts) {
        const AirInst &inst = fn.insts[ii];
        if (inst.op == InstOp::Ret) {
            if (is_inlined) {
                emit_inline_return(inst);
            } else {
                emit_return_outputs(inst);
            }
            if (multi_block) {
                nir_store_var(&b, done_var, nir_imm_bool(&b, true), 1);
            }
        } else if (inst.op == InstOp::Unreachable) {
            if (multi_block) {
                nir_store_var(&b, done_var, nir_imm_bool(&b, true), 1);
            }
        } else if (inst.op == InstOp::Br) {
            if (inst.false_bb == kInvalidId) {
                emit_phi_edge_copies(bi, inst.true_bb);
                nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.true_bb)), 1);
            } else {
                nir_def *cond = coerce_bits(&b, get_val(inst.operands[0]), 1, false);
                nir_push_if(&b, cond);
                emit_phi_edge_copies(bi, inst.true_bb);
                nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.true_bb)), 1);
                nir_push_else(&b, nullptr);
                emit_phi_edge_copies(bi, inst.false_bb);
                nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.false_bb)), 1);
                nir_pop_if(&b, nullptr);
            }
        } else if (inst.op == InstOp::Switch) {
            nir_def *cond = get_val(inst.operands[0]);
            // Default first, then overwrite if a case matches.
            emit_phi_edge_copies(bi, inst.switch_default_bb);
            nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.switch_default_bb)), 1);
            for (size_t ci = 0; ci < inst.switch_vals.size() && ci < inst.switch_bbs.size(); ++ci) {
                nir_def *eq = nir_ieq_imm(&b, cond, static_cast<int64_t>(inst.switch_vals[ci]));
                nir_push_if(&b, eq);
                emit_phi_edge_copies(bi, inst.switch_bbs[ci]);
                nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.switch_bbs[ci])), 1);
                nir_pop_if(&b, nullptr);
            }
        } else {
            lower_instruction(inst);
        }
    }
}

bool AirToNirConverter::is_inlineable_terminal_block(uint32_t bb) const {
    if (is_inlined || bb >= fn.blocks.size() || fn.blocks[bb].insts.empty()) {
        return false;
    }
    const auto &insts = fn.blocks[bb].insts;
    const AirInst &term = fn.insts[insts.back()];
    if (term.op != InstOp::Ret && term.op != InstOp::Unreachable) {
        return false;
    }
    uint32_t pure_count = 0u;
    for (size_t i = 0; i + 1 < insts.size(); ++i) {
        const AirInst &ins = fn.insts[insts[i]];
        if (ins.op == InstOp::Phi) {
            continue;
        }
        const bool is_pure = (ins.op == InstOp::Nop ||
                              ins.op == InstOp::BinOp ||
                              ins.op == InstOp::UnOp ||
                              ins.op == InstOp::Cast ||
                              ins.op == InstOp::Cmp ||
                              ins.op == InstOp::Select ||
                              ins.op == InstOp::ExtractElt ||
                              ins.op == InstOp::InsertElt ||
                              ins.op == InstOp::ShuffleVec ||
                              ins.op == InstOp::ExtractVal ||
                              ins.op == InstOp::InsertVal ||
                              ins.op == InstOp::Gep ||
                              ins.op == InstOp::Freeze);
        if (!is_pure || ++pure_count > 4u) {
            return false;
        }
    }
    return true;
}

void AirToNirConverter::emit_terminal_jump(InstOp op) {
    if (op == InstOp::Ret && nir->info.stage == MESA_SHADER_FRAGMENT) {
        nir_jump(&b, nir_jump_return);
    } else {
        nir_jump(&b, nir_jump_halt);
    }
}

void AirToNirConverter::emit_inlined_terminal_block(uint32_t from_bb, uint32_t exit_bb) {
    emit_phi_edge_copies(from_bb, exit_bb);
    // Preserve caller block-local SSA/agg maps for sibling branch arms.
    auto saved_ssa = std::move(ssa_map);
    auto saved_agg = std::move(agg_map);
    ssa_map.clear();
    agg_map.clear();
    const AirBasicBlock &bb = fn.blocks[exit_bb];
    for (uint32_t ii : bb.insts) {
        const AirInst &inst = fn.insts[ii];
        if (inst.op == InstOp::Ret) {
            emit_return_outputs(inst);
            emit_terminal_jump(InstOp::Ret);
            break;
        } else if (inst.op == InstOp::Unreachable) {
            emit_terminal_jump(InstOp::Unreachable);
            break;
        } else if (inst.op != InstOp::Phi) {
            lower_instruction(inst);
        }
    }
    ssa_map = std::move(saved_ssa);
    agg_map = std::move(saved_agg);
}

void AirToNirConverter::emit_structured_jump(uint32_t from_bb,
                                             uint32_t target_bb,
                                             uint32_t loop_header,
                                             uint32_t loop_last_bb,
                                             uint32_t range_lo,
                                             uint32_t range_hi,
                                             const std::vector<int> &pos_of,
                                             nir_variable *pc_var) {
    if (is_inlineable_terminal_block(target_bb)) {
        emit_inlined_terminal_block(from_bb, target_bb);
        return;
    }
    emit_phi_edge_copies(from_bb, target_bb);
    nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(target_bb)), 1);
    if (loop_header != kInvalidId) {
        if (target_bb == loop_header) {
            if (from_bb != loop_last_bb) {
                nir_jump(&b, nir_jump_continue);
            }
        } else if (target_bb >= pos_of.size() ||
                   pos_of[target_bb] < static_cast<int>(range_lo) ||
                   pos_of[target_bb] > static_cast<int>(range_hi)) {
            nir_jump(&b, nir_jump_break);
        }
    }
}

void AirToNirConverter::emit_structured_block(uint32_t bi,
                                              uint32_t loop_header,
                                              uint32_t loop_last_bb,
                                              uint32_t range_lo,
                                              uint32_t range_hi,
                                              const std::vector<int> &pos_of,
                                              nir_variable *pc_var,
                                              bool skip_terminator) {
    ssa_map.clear();
    agg_map.clear();
    const AirBasicBlock &bb = fn.blocks[bi];
    for (uint32_t ii : bb.insts) {
        const AirInst &inst = fn.insts[ii];
        const bool is_term = (inst.op == InstOp::Ret ||
                              inst.op == InstOp::Unreachable ||
                              inst.op == InstOp::Br ||
                              inst.op == InstOp::Switch);
        if (is_term && skip_terminator) {
            break;
        }
        if (inst.op == InstOp::Ret) {
            if (is_inlined) {
                emit_inline_return(inst);
                nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(kInvalidId)), 1);
                if (loop_header != kInvalidId) {
                    nir_jump(&b, nir_jump_break);
                }
            } else {
                emit_return_outputs(inst);
                emit_terminal_jump(InstOp::Ret);
            }
            break;
        } else if (inst.op == InstOp::Unreachable) {
            if (is_inlined) {
                nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(kInvalidId)), 1);
                if (loop_header != kInvalidId) {
                    nir_jump(&b, nir_jump_break);
                }
            } else {
                emit_terminal_jump(InstOp::Unreachable);
            }
            break;
        } else if (inst.op == InstOp::Br) {
            if (inst.false_bb == kInvalidId) {
                emit_structured_jump(bi, inst.true_bb, loop_header, loop_last_bb, range_lo, range_hi, pos_of, pc_var);
            } else {
                nir_def *cond = coerce_bits(&b, get_val(inst.operands[0]), 1, false);
                nir_push_if(&b, cond);
                emit_structured_jump(bi, inst.true_bb, loop_header, loop_last_bb, range_lo, range_hi, pos_of, pc_var);
                nir_push_else(&b, nullptr);
                emit_structured_jump(bi, inst.false_bb, loop_header, loop_last_bb, range_lo, range_hi, pos_of, pc_var);
                nir_pop_if(&b, nullptr);
            }
        } else if (inst.op == InstOp::Switch) {
            nir_def *cond = get_val(inst.operands[0]);
            const size_t ncases = std::min(inst.switch_vals.size(), inst.switch_bbs.size());
            for (size_t ci = 0; ci < ncases; ++ci) {
                nir_def *eq = nir_ieq_imm(&b, cond, static_cast<int64_t>(inst.switch_vals[ci]));
                nir_push_if(&b, eq);
                emit_structured_jump(
                    bi, inst.switch_bbs[ci], loop_header, loop_last_bb, range_lo, range_hi, pos_of, pc_var);
                nir_push_else(&b, nullptr);
            }
            emit_structured_jump(
                bi, inst.switch_default_bb, loop_header, loop_last_bb, range_lo, range_hi, pos_of, pc_var);
            for (size_t ci = 0; ci < ncases; ++ci) {
                nir_pop_if(&b, nullptr);
            }
        } else {
            lower_instruction(inst);
        }
    }
}

void AirToNirConverter::emit_structured_range(uint32_t lo,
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
                                              nir_variable *pc_var) {
    const uint32_t loop_last_bb = (loop_header != kInvalidId && loop_hi < order.size()) ? order[loop_hi] : kInvalidId;

    auto edge_exits_via_jump = [&](uint32_t from_node, uint32_t target_node) -> bool {
        if (loop_header == kInvalidId) {
            return false;
        }
        if (target_node == loop_header) {
            return from_node != loop_last_bb;
        }
        const int tp = (target_node < pos_of.size()) ? pos_of[target_node] : -1;
        return tp < static_cast<int>(loop_lo) || tp > static_cast<int>(loop_hi);
    };

    auto loop_needs_exit_check = [&](uint32_t l_lo, uint32_t l_hi) -> bool {
        uint32_t inner_end = 0u;
        bool in_inner = false;
        for (uint32_t k = l_lo; k <= l_hi; ++k) {
            const uint32_t node = order[k];
            if (in_inner && k > inner_end) {
                in_inner = false;
            }
            if (!in_inner && k > l_lo) {
                auto inner_it = loop_end_pos.find(node);
                if (inner_it != loop_end_pos.end()) {
                    in_inner = true;
                    inner_end = inner_it->second;
                }
            }
            if (fn.blocks[node].insts.empty()) {
                return true;
            }
            if (in_inner) {
                const AirInst &t = fn.insts[fn.blocks[node].insts.back()];
                if (is_inlined && (t.op == InstOp::Ret || t.op == InstOp::Unreachable)) {
                    return true;
                }
                for (uint32_t s : succ[node]) {
                    if (is_inlineable_terminal_block(s)) {
                        continue;
                    }
                    const int sp = (s < pos_of.size()) ? pos_of[s] : -1;
                    if (sp < static_cast<int>(l_lo) || sp > static_cast<int>(l_hi)) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    // Check if sub-interval [sub_lo..sub_hi] has single entry at sub_lo (only from entry_pred)
    // and all outgoing forward edges target >= merge_pos (or exit/continue the enclosing loop).
    auto is_self_contained = [&](uint32_t sub_lo, uint32_t sub_hi, uint32_t entry_pred, uint32_t merge_pos) -> bool {
        if (sub_lo > sub_hi || sub_hi >= merge_pos) {
            return false;
        }
        uint32_t inner_end = 0u;
        bool in_inner = false;
        for (uint32_t k = sub_lo; k <= sub_hi; ++k) {
            const uint32_t node = order[k];
            if (in_inner && k > inner_end) {
                in_inner = false;
            }
            auto lit = loop_end_pos.find(node);
            if (lit != loop_end_pos.end()) {
                if (lit->second > sub_hi) {
                    return false;
                }
                if (!in_inner && node != loop_header) {
                    in_inner = true;
                    inner_end = lit->second;
                }
            }
            for (uint32_t p : pred[node]) {
                const int pp = pos_of[p];
                if (pp < 0)
                    continue;
                const bool in_sub = (static_cast<uint32_t>(pp) >= sub_lo && static_cast<uint32_t>(pp) <= sub_hi);
                if (!in_sub && !(k == sub_lo && p == entry_pred)) {
                    return false;
                }
            }
            for (uint32_t s : succ[node]) {
                if (is_inlineable_terminal_block(s)) {
                    continue;
                }
                const int sp = pos_of[s];
                if (sp < 0)
                    continue;
                const uint32_t su = static_cast<uint32_t>(sp);
                if (su > sub_hi && su < merge_pos && !(!in_inner && edge_exits_via_jump(node, s))) {
                    return false;
                }
            }
        }
        return true;
    };

    // Collect forward/escaping PC targets leaving [r_lo..r_hi] that do not exit via a jump.
    auto add_region_outgoing = [&](uint32_t r_lo,
                                   uint32_t r_hi,
                                   bool allow_loop_jumps,
                                   std::unordered_set<uint32_t> &live_pos,
                                   bool &has_external) {
        uint32_t inner_end = 0u;
        bool in_inner = false;
        for (uint32_t k = r_lo; k <= r_hi; ++k) {
            const uint32_t node = order[k];
            if (in_inner && k > inner_end) {
                in_inner = false;
            }
            if (!in_inner && node != loop_header) {
                auto lit = loop_end_pos.find(node);
                if (lit != loop_end_pos.end()) {
                    in_inner = true;
                    inner_end = lit->second;
                }
            }
            const bool can_jump_enclosing = allow_loop_jumps && !in_inner;
            if (fn.blocks[node].insts.empty()) {
                has_external = true;
                continue;
            }
            const AirInst &t = fn.insts[fn.blocks[node].insts.back()];
            if (t.op == InstOp::Ret || t.op == InstOp::Unreachable) {
                if (!is_inlined) {
                    continue;
                }
                if (!can_jump_enclosing || loop_header == kInvalidId) {
                    has_external = true;
                }
                continue;
            }
            for (uint32_t s : succ[node]) {
                if (is_inlineable_terminal_block(s)) {
                    continue;
                }
                const int sp = (s < pos_of.size()) ? pos_of[s] : -1;
                if (sp >= static_cast<int>(r_lo) && sp <= static_cast<int>(r_hi)) {
                    continue;
                }
                if (can_jump_enclosing && edge_exits_via_jump(node, s)) {
                    continue;
                }
                if (sp > static_cast<int>(r_hi) && sp <= static_cast<int>(hi)) {
                    live_pos.insert(static_cast<uint32_t>(sp));
                } else {
                    has_external = true;
                }
            }
        }
    };

    std::unordered_set<uint32_t> live_pos;
    live_pos.insert(lo);
    bool has_external = false;
    uint32_t idx = lo;
    while (idx <= hi) {
        if (live_pos.empty()) {
            break;
        }
        if (!live_pos.count(idx)) {
            ++idx;
            continue;
        }
        const uint32_t u = order[idx];
        const bool guard = (live_pos.size() > 1u || has_external);
        if (guard && idx > lo && idx < hi) {
            // Coalesce a maximal single-entry contiguous sub-region [idx..best_hi] rooted at u
            // under one `if (pc == u)` guard instead of re-checking `pc_var` at every block/loop
            // boundary (which injects phantom PHI merges for locals initialized inside the region,
            // notably after short-circuit `&&`/`||` merges in GLIR/OpenCL shaders).
            uint32_t limit = hi;
            for (uint32_t lp : live_pos) {
                if (lp > idx && lp <= limit) {
                    limit = lp - 1u;
                }
            }
            uint32_t best_hi = idx;
            uint32_t cand_end = idx;
            bool blocked = false;
            for (uint32_t k = idx; k <= limit; ++k) {
                const uint32_t knode = order[k];
                if (knode != loop_header) {
                    auto klit = loop_end_pos.find(knode);
                    if (klit != loop_end_pos.end()) {
                        if (klit->second > limit) {
                            blocked = true;
                            break;
                        }
                        if (klit->second > cand_end) {
                            cand_end = klit->second;
                        }
                    }
                }
                if (k > idx) {
                    for (uint32_t p : pred[knode]) {
                        const int pp = pos_of[p];
                        if (pp < 0) {
                            continue;
                        }
                        const uint32_t pu = static_cast<uint32_t>(pp);
                        if (pu < idx || pu > limit) {
                            blocked = true;
                            break;
                        }
                        if (pu > cand_end) {
                            // Backedge from within [idx..limit] not enclosed by a loop header in [idx..k].
                            blocked = true;
                            break;
                        }
                    }
                    if (blocked) {
                        break;
                    }
                }
                if (k == cand_end) {
                    best_hi = cand_end;
                    cand_end = k + 1u;
                }
            }
            auto ulit = loop_end_pos.find(u);
            const bool is_just_single_loop = (ulit != loop_end_pos.end() && u != loop_header && best_hi == ulit->second);
            if (best_hi > idx && !is_just_single_loop) {
                nir_push_if(&b, nir_ieq_imm(&b, nir_load_var(&b, pc_var), static_cast<int>(u)));
                emit_structured_range(idx,
                                      best_hi,
                                      loop_header,
                                      loop_lo,
                                      loop_hi,
                                      order,
                                      pos_of,
                                      succ,
                                      pred,
                                      loop_end_pos,
                                      block_cross_vars,
                                      pc_var);
                nir_pop_if(&b, nullptr);
                live_pos.erase(idx);
                add_region_outgoing(idx, best_hi, true, live_pos, has_external);
                idx = best_hi + 1u;
                continue;
            }
        }
        auto lit = loop_end_pos.find(u);
        if (lit != loop_end_pos.end() && u != loop_header) {
            const uint32_t sub_hi = lit->second;
            if (guard) {
                nir_push_if(&b, nir_ieq_imm(&b, nir_load_var(&b, pc_var), static_cast<int>(u)));
            }
            nir_push_loop(&b);
            // Kill cross-block SSA vars defined strictly inside this loop at header entry
            // so conditional dispatch guards cannot pin phantom loop-carried PHI live ranges.
            for (uint32_t k = idx + 1; k <= sub_hi; ++k) {
                for (nir_variable *v : block_cross_vars[order[k]]) {
                    const unsigned comps = glsl_get_vector_elements(v->type);
                    const unsigned bits = glsl_get_bit_size(v->type);
                    if (comps >= 1u && comps <= 16u && bits >= 1u) {
                        store_var_typed(&b, v, nir_undef(&b, comps, bits));
                    }
                }
            }
            emit_structured_range(
                idx, sub_hi, u, idx, sub_hi, order, pos_of, succ, pred, loop_end_pos, block_cross_vars, pc_var);
            if (loop_needs_exit_check(idx, sub_hi) && !nir_block_ends_in_jump(nir_cursor_current_block(b.cursor))) {
                nir_push_if(&b, nir_ine_imm(&b, nir_load_var(&b, pc_var), static_cast<int>(u)));
                nir_jump(&b, nir_jump_break);
                nir_pop_if(&b, nullptr);
            }
            nir_pop_loop(&b, nullptr);
            if (guard) {
                nir_pop_if(&b, nullptr);
            }
            live_pos.erase(idx);
            add_region_outgoing(idx, sub_hi, false, live_pos, has_external);
            idx = sub_hi + 1;
            continue;
        }

        if (guard) {
            nir_push_if(&b, nir_ieq_imm(&b, nir_load_var(&b, pc_var), static_cast<int>(u)));
        }

        const AirInst *term = fn.blocks[u].insts.empty() ? nullptr : &fn.insts[fn.blocks[u].insts.back()];
        bool emitted_nested = false;
        if (term &&
            term->op == InstOp::Br &&
            term->false_bb != kInvalidId &&
            term->true_bb != term->false_bb &&
            term->true_bb < pos_of.size() &&
            term->false_bb < pos_of.size()) {
            // Inline shared terminal exit branch directly so fallthrough stays active without pc_var.
            if (idx + 1 <= hi) {
                const uint32_t next_bb = order[idx + 1];
                const bool true_is_next = (term->true_bb == next_bb && is_inlineable_terminal_block(term->false_bb));
                const bool false_is_next = (term->false_bb == next_bb && is_inlineable_terminal_block(term->true_bb));
                if (true_is_next || false_is_next) {
                    const uint32_t exit_bb = true_is_next ? term->false_bb : term->true_bb;
                    emit_structured_block(u, loop_header, loop_last_bb, loop_lo, loop_hi, pos_of, pc_var, true);
                    nir_def *exit_cond = coerce_bits(&b, get_val(term->operands[0]), 1, false);
                    if (true_is_next) {
                        exit_cond = nir_inot(&b, exit_cond);
                    }
                    nir_push_if(&b, exit_cond);
                    emit_inlined_terminal_block(u, exit_bb);
                    nir_pop_if(&b, nullptr);
                    emit_phi_edge_copies(u, next_bb);
                    nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(next_bb)), 1);
                    if (guard) {
                        nir_pop_if(&b, nullptr);
                    }
                    live_pos.erase(idx);
                    live_pos.insert(idx + 1);
                    ++idx;
                    emitted_nested = true;
                }
            }
        }

        // Detect direct structured if-then / if-then-else regions rooted at u.
        if (!emitted_nested &&
            term &&
            term->op == InstOp::Br &&
            term->false_bb != kInvalidId &&
            term->true_bb != term->false_bb &&
            term->true_bb < pos_of.size() &&
            term->false_bb < pos_of.size()) {
            const int tp = pos_of[term->true_bb];
            const int fp = pos_of[term->false_bb];
            // Normalize so first_bb is at idx + 1 when possible.
            bool swapped = false;
            uint32_t first_bb = term->true_bb;
            uint32_t second_bb = term->false_bb;
            int p1 = tp;
            int p2 = fp;
            if (fp == static_cast<int>(idx + 1) && tp > fp) {
                swapped = true;
                first_bb = term->false_bb;
                second_bb = term->true_bb;
                p1 = fp;
                p2 = tp;
            }
            if (p1 == static_cast<int>(idx + 1) && p2 > p1 && p2 <= static_cast<int>(hi + 1)) {
                const uint32_t u2 = static_cast<uint32_t>(p2);
                // Prefer if-then-else when the first arm branches past u2 to a downstream merge.
                bool then_jumps_past_u2 = false;
                if (u2 <= hi) {
                    for (uint32_t k = idx + 1; k < u2 && !then_jumps_past_u2; ++k) {
                        const uint32_t knode = order[k];
                        for (uint32_t s : succ[knode]) {
                            if (edge_exits_via_jump(knode, s) || is_inlineable_terminal_block(s)) {
                                continue;
                            }
                            if (pos_of[s] > static_cast<int>(u2)) {
                                then_jumps_past_u2 = true;
                                break;
                            }
                        }
                    }
                }

                auto try_emit_if_then_else = [&]() -> bool {
                    if (u2 > hi) {
                        return false;
                    }
                    uint32_t min_merge = u2 + 1u;
                    for (uint32_t k = idx + 1; k < u2; ++k) {
                        const uint32_t knode = order[k];
                        for (uint32_t s : succ[knode]) {
                            if (edge_exits_via_jump(knode, s) || is_inlineable_terminal_block(s)) {
                                continue;
                            }
                            const int sp = pos_of[s];
                            if (sp > static_cast<int>(u2) && sp <= static_cast<int>(hi + 1)) {
                                const uint32_t su = static_cast<uint32_t>(sp);
                                if (su > min_merge) {
                                    min_merge = su;
                                }
                            }
                        }
                    }
                    uint32_t merge_pos = 0u;
                    for (uint32_t cand = min_merge; cand <= hi + 1; ++cand) {
                        if (is_self_contained(idx + 1, u2 - 1, u, cand) && is_self_contained(u2, cand - 1, u, cand)) {
                            merge_pos = cand;
                            break;
                        }
                    }
                    if (merge_pos <= u2) {
                        return false;
                    }
                    emit_structured_block(u, loop_header, loop_last_bb, loop_lo, loop_hi, pos_of, pc_var, true);
                    nir_def *cond = coerce_bits(&b, get_val(term->operands[0]), 1, false);
                    if (swapped) {
                        cond = nir_inot(&b, cond);
                    }
                    auto saved_ssa = ssa_map;
                    auto saved_agg = agg_map;
                    nir_push_if(&b, cond);
                    emit_phi_edge_copies(u, first_bb);
                    nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(first_bb)), 1);
                    emit_structured_range(idx + 1,
                                          u2 - 1,
                                          loop_header,
                                          loop_lo,
                                          loop_hi,
                                          order,
                                          pos_of,
                                          succ,
                                          pred,
                                          loop_end_pos,
                                          block_cross_vars,
                                          pc_var);
                    nir_push_else(&b, nullptr);
                    ssa_map = std::move(saved_ssa);
                    agg_map = std::move(saved_agg);
                    emit_phi_edge_copies(u, second_bb);
                    nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(second_bb)), 1);
                    emit_structured_range(u2,
                                          merge_pos - 1,
                                          loop_header,
                                          loop_lo,
                                          loop_hi,
                                          order,
                                          pos_of,
                                          succ,
                                          pred,
                                          loop_end_pos,
                                          block_cross_vars,
                                          pc_var);
                    nir_pop_if(&b, nullptr);
                    if (guard) {
                        nir_pop_if(&b, nullptr);
                    }
                    live_pos.erase(idx);
                    add_region_outgoing(idx + 1, merge_pos - 1, true, live_pos, has_external);
                    idx = merge_pos;
                    return true;
                };

                if (then_jumps_past_u2 && try_emit_if_then_else()) {
                    emitted_nested = true;
                } else if (is_self_contained(idx + 1, u2 - 1, u, u2)) {
                    emit_structured_block(u, loop_header, loop_last_bb, loop_lo, loop_hi, pos_of, pc_var, true);
                    nir_def *cond = coerce_bits(&b, get_val(term->operands[0]), 1, false);
                    if (swapped) {
                        cond = nir_inot(&b, cond);
                    }
                    // Preserve u's block-local SSA/agg bindings across recursive then-branch lowering
                    // so else-edge PHI copies from u still read u's values (which dominate both arms).
                    auto saved_ssa = ssa_map;
                    auto saved_agg = agg_map;
                    nir_push_if(&b, cond);
                    emit_phi_edge_copies(u, first_bb);
                    nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(first_bb)), 1);
                    emit_structured_range(idx + 1,
                                          u2 - 1,
                                          loop_header,
                                          loop_lo,
                                          loop_hi,
                                          order,
                                          pos_of,
                                          succ,
                                          pred,
                                          loop_end_pos,
                                          block_cross_vars,
                                          pc_var);
                    nir_push_else(&b, nullptr);
                    ssa_map = std::move(saved_ssa);
                    agg_map = std::move(saved_agg);
                    emit_structured_jump(u, second_bb, loop_header, loop_last_bb, loop_lo, loop_hi, pos_of, pc_var);
                    nir_pop_if(&b, nullptr);
                    if (guard) {
                        nir_pop_if(&b, nullptr);
                    }
                    live_pos.erase(idx);
                    add_region_outgoing(idx, u2 - 1, true, live_pos, has_external);
                    idx = u2;
                    emitted_nested = true;
                } else if (!then_jumps_past_u2 && try_emit_if_then_else()) {
                    emitted_nested = true;
                }
            }
        }

        if (!emitted_nested) {
            emit_structured_block(u, loop_header, loop_last_bb, loop_lo, loop_hi, pos_of, pc_var, false);
            if (!guard && nir_block_ends_in_jump(nir_cursor_current_block(b.cursor))) {
                break;
            }
            if (guard) {
                nir_pop_if(&b, nullptr);
            }
            live_pos.erase(idx);
            add_region_outgoing(idx, idx, true, live_pos, has_external);
            ++idx;
        }
    }
}

bool AirToNirConverter::try_emit_structured_cfg(nir_variable *pc_var) {
    const size_t N = fn.blocks.size();
    if (N == 0) {
        return true;
    }
    std::vector<std::vector<uint32_t>> succ(N), pred(N);
    auto add_edge = [&](uint32_t u, uint32_t v) {
        if (v >= N) {
            return;
        }
        if (std::find(succ[u].begin(), succ[u].end(), v) == succ[u].end()) {
            succ[u].push_back(v);
            pred[v].push_back(u);
        }
    };
    for (uint32_t bi = 0; bi < N; ++bi) {
        if (fn.blocks[bi].insts.empty()) {
            continue;
        }
        const AirInst &term = fn.insts[fn.blocks[bi].insts.back()];
        if (term.op == InstOp::Br) {
            add_edge(bi, term.true_bb);
            if (term.false_bb != kInvalidId) {
                add_edge(bi, term.false_bb);
            }
        } else if (term.op == InstOp::Switch) {
            add_edge(bi, term.switch_default_bb);
            for (uint32_t t : term.switch_bbs) {
                add_edge(bi, t);
            }
        }
    }

    // Initial RPO to compute dominators via Cooper-Harvey-Kennedy.
    std::vector<uint8_t> vis(N, 0);
    std::vector<uint32_t> rpo;
    rpo.reserve(N);
    auto dfs_init = [&](auto &&self, uint32_t u) -> void {
        vis[u] = 1;
        for (uint32_t v : succ[u]) {
            if (!vis[v]) {
                self(self, v);
            }
        }
        rpo.push_back(u);
    };
    dfs_init(dfs_init, 0);
    std::reverse(rpo.begin(), rpo.end());

    std::vector<int> rpo_idx(N, -1);
    for (size_t i = 0; i < rpo.size(); ++i) {
        rpo_idx[rpo[i]] = static_cast<int>(i);
    }

    std::vector<int> idom_rpo(rpo.size(), -1);
    idom_rpo[0] = 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t i = 1; i < rpo.size(); ++i) {
            const uint32_t u = rpo[i];
            int new_idom = -1;
            for (uint32_t p : pred[u]) {
                const int pi = rpo_idx[p];
                if (pi >= 0 && idom_rpo[pi] != -1) {
                    if (new_idom == -1) {
                        new_idom = pi;
                    } else {
                        int a = pi;
                        int b_idx = new_idom;
                        while (a != b_idx) {
                            while (a > b_idx)
                                a = idom_rpo[a];
                            while (b_idx > a)
                                b_idx = idom_rpo[b_idx];
                        }
                        new_idom = a;
                    }
                }
            }
            if (new_idom != -1 && idom_rpo[i] != new_idom) {
                idom_rpo[i] = new_idom;
                changed = true;
            }
        }
    }

    auto dominates = [&](uint32_t a, uint32_t b_node) -> bool {
        const int ai = rpo_idx[a];
        int bi = rpo_idx[b_node];
        if (ai < 0 || bi < 0) {
            return false;
        }
        while (bi > ai) {
            bi = idom_rpo[bi];
        }
        return bi == ai;
    };

    // Collect natural loops for all dominating back-edges; reject irreducible back-edges.
    std::unordered_map<uint32_t, std::unordered_set<uint32_t>> loop_nodes;
    for (uint32_t u : rpo) {
        for (uint32_t v : succ[u]) {
            if (dominates(v, u)) {
                auto &lset = loop_nodes[v];
                lset.insert(v);
                if (lset.insert(u).second) {
                    std::vector<uint32_t> work {u};
                    while (!work.empty()) {
                        const uint32_t cur = work.back();
                        work.pop_back();
                        for (uint32_t p : pred[cur]) {
                            if (rpo_idx[p] >= 0 && lset.insert(p).second) {
                                work.push_back(p);
                            }
                        }
                    }
                }
            } else if (rpo_idx[v] <= rpo_idx[u]) {
                return false;
            }
        }
    }

    // Build loop-contiguous topological order via nested-loop Kahn's algorithm:
    // because every loop header dominates its loop body, no non-header body node has
    // forward predecessors outside the loop, guaranteeing exact contiguity for every loop.
    std::vector<uint32_t> in_deg(N, 0);
    std::vector<std::vector<uint32_t>> fwd_succ(N);
    for (uint32_t u : rpo) {
        for (uint32_t v : succ[u]) {
            auto lit = loop_nodes.find(v);
            if (lit != loop_nodes.end() && lit->second.count(u)) {
                continue;
            }
            fwd_succ[u].push_back(v);
            in_deg[v]++;
        }
    }

    std::vector<uint32_t> order;
    order.reserve(rpo.size());
    struct LoopFrame {
        uint32_t hdr;
        std::vector<uint32_t> ready;
    };
    std::vector<LoopFrame> stack;
    stack.push_back(LoopFrame {kInvalidId, {0u}});

    while (!stack.empty()) {
        auto &top = stack.back();
        if (top.ready.empty()) {
            stack.pop_back();
            continue;
        }
        const uint32_t u = top.ready.back();
        top.ready.pop_back();
        order.push_back(u);

        if (loop_nodes.count(u) && u != top.hdr) {
            stack.push_back(LoopFrame {u, {}});
        }

        // Route newly ready successors into the innermost enclosing active loop frame.
        for (auto it = fwd_succ[u].rbegin(); it != fwd_succ[u].rend(); ++it) {
            const uint32_t v = *it;
            if (in_deg[v] > 0 && --in_deg[v] == 0) {
                size_t target_frame = 0;
                for (size_t fi = stack.size(); fi > 1; --fi) {
                    if (loop_nodes[stack[fi - 1].hdr].count(v)) {
                        target_frame = fi - 1;
                        break;
                    }
                }
                stack[target_frame].ready.push_back(v);
            }
        }
    }
    if (order.size() != rpo.size()) {
        return false;
    }

    std::vector<int> pos_of(N, -1);
    for (size_t i = 0; i < order.size(); ++i) {
        pos_of[order[i]] = static_cast<int>(i);
    }

    // Verify contiguity of every natural loop and strict forward/back-edge ordering.
    std::unordered_map<uint32_t, uint32_t> loop_end_pos;
    for (const auto &kv : loop_nodes) {
        const uint32_t hdr = kv.first;
        const int hpos = pos_of[hdr];
        if (hpos < 0) {
            return false;
        }
        int min_p = hpos;
        int max_p = hpos;
        for (uint32_t node : kv.second) {
            const int p = pos_of[node];
            if (p < 0) {
                return false;
            }
            if (p < min_p)
                min_p = p;
            if (p > max_p)
                max_p = p;
        }
        if (min_p != hpos || static_cast<size_t>(max_p - min_p + 1) != kv.second.size()) {
            return false;
        }
        loop_end_pos[hdr] = static_cast<uint32_t>(max_p);
    }

    for (uint32_t u : order) {
        for (uint32_t v : succ[u]) {
            if (pos_of[v] <= pos_of[u]) {
                auto lit = loop_nodes.find(v);
                if (lit == loop_nodes.end() || !lit->second.count(u)) {
                    return false;
                }
            }
        }
    }

    std::vector<std::vector<nir_variable *>> block_cross_vars(N);
    for (const auto &kv : cross_var_def_bb) {
        if (kv.second < N) {
            auto vit = cross_vars.find(kv.first);
            if (vit != cross_vars.end() && vit->second) {
                block_cross_vars[kv.second].push_back(vit->second);
            }
        }
    }

    nir_store_var(&b, pc_var, nir_imm_int(&b, 0), 1);
    emit_structured_range(0,
                          static_cast<uint32_t>(order.size() - 1),
                          kInvalidId,
                          0,
                          static_cast<uint32_t>(order.size() - 1),
                          order,
                          pos_of,
                          succ,
                          pred,
                          loop_end_pos,
                          block_cross_vars,
                          pc_var);
    return true;
}

void AirToNirConverter::emit_dispatch_tree(
    nir_def *pc, uint32_t lo, uint32_t hi, nir_variable *pc_var, nir_variable *done_var) {
    if (lo == hi) {
        emit_block_body(lo, pc_var, done_var);
        return;
    }
    const uint32_t mid = lo + (hi - lo) / 2;
    nir_push_if(&b, nir_uge_imm(&b, pc, mid + 1));
    emit_dispatch_tree(pc, mid + 1, hi, pc_var, done_var);
    nir_push_else(&b, nullptr);
    emit_dispatch_tree(pc, lo, mid, pc_var, done_var);
    nir_pop_if(&b, nullptr);
}

}
