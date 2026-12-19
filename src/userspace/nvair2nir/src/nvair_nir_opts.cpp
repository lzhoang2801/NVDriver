//
// nvair_nir_opts.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_nir_bridge.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

namespace nvair {

bool trace_scratch_addr_rec(nir_def *d,
                            const nvair::ScratchLayoutInfo &layout,
                            std::vector<bool> &out,
                            std::unordered_set<nir_def *> &path_vis,
                            int depth) {
    if (!d || depth > 24) {
        return false;
    }
    if (!path_vis.insert(d).second) {
        return true;
    }
    struct ScopeErase {
        std::unordered_set<nir_def *> &s;
        nir_def *k;
        ~ScopeErase() { s.erase(k); }
    } guard {path_vis, d};

    const size_t nreg = layout.regions.size();
    auto find_dyn_region = [&](uint32_t off) -> int {
        for (size_t r = 0u; r < nreg; ++r) {
            if (layout.regions[r].ever_dynamic && off >= layout.regions[r].start && off < layout.regions[r].end) {
                return static_cast<int>(r);
            }
        }
        return -1;
    };

    nir_instr *ins = nir_def_instr(d);
    if (ins->type == nir_instr_type_load_const) {
        const uint32_t c =
            static_cast<uint32_t>(nir_const_value_as_uint(nir_instr_as_load_const(ins)->value[0], d->bit_size));
        const int r = find_dyn_region(c);
        if (r < 0) {
            return false;
        }
        out[static_cast<size_t>(r)] = true;
        return true;
    }
    if (ins->type == nir_instr_type_phi) {
        nir_phi_instr *phi = nir_instr_as_phi(ins);
        bool any = false;
        nir_foreach_phi_src(psrc, phi) {
            any = true;
            if (!trace_scratch_addr_rec(psrc->src.ssa, layout, out, path_vis, depth + 1)) {
                return false;
            }
        }
        return any;
    }
    if (ins->type != nir_instr_type_alu) {
        return false;
    }
    nir_alu_instr *alu = nir_instr_as_alu(ins);
    switch (alu->op) {
    case nir_op_mov:
    case nir_op_u2u32:
    case nir_op_i2i32:
    case nir_op_u2u64:
    case nir_op_i2i64:
        return trace_scratch_addr_rec(alu->src[0].src.ssa, layout, out, path_vis, depth + 1);
    case nir_op_bcsel:
        return trace_scratch_addr_rec(alu->src[1].src.ssa, layout, out, path_vis, depth + 1) &&
               trace_scratch_addr_rec(alu->src[2].src.ssa, layout, out, path_vis, depth + 1);
    case nir_op_iadd:
    case nir_op_ior: {
        const bool c0 = nir_src_is_const(alu->src[0].src);
        const bool c1 = nir_src_is_const(alu->src[1].src);
        if (c0 != c1) {
            const uint32_t c = static_cast<uint32_t>(nir_src_as_uint(c0 ? alu->src[0].src : alu->src[1].src));
            nir_def *dyn = c0 ? alu->src[1].src.ssa : alu->src[0].src.ssa;
            std::vector<bool> tmp_dyn(nreg, false);
            const bool ok_dyn = trace_scratch_addr_rec(dyn, layout, tmp_dyn, path_vis, depth + 1);
            const int r_const = find_dyn_region(c);
            if (ok_dyn) {
                for (size_t r = 0u; r < nreg; ++r) {
                    out[r] = out[r] || tmp_dyn[r];
                }
                if (r_const >= 0) {
                    out[static_cast<size_t>(r_const)] = true;
                }
                return true;
            }
            if (r_const >= 0) {
                out[static_cast<size_t>(r_const)] = true;
                return true;
            }
            return false;
        }
        std::vector<bool> tmp0(nreg, false);
        std::vector<bool> tmp1(nreg, false);
        const bool ok0 = trace_scratch_addr_rec(alu->src[0].src.ssa, layout, tmp0, path_vis, depth + 1);
        const bool ok1 = trace_scratch_addr_rec(alu->src[1].src.ssa, layout, tmp1, path_vis, depth + 1);
        if (ok0 && !ok1) {
            for (size_t r = 0u; r < nreg; ++r)
                out[r] = out[r] || tmp0[r];
            return true;
        }
        if (ok1 && !ok0) {
            for (size_t r = 0u; r < nreg; ++r)
                out[r] = out[r] || tmp1[r];
            return true;
        }
        if (ok0 && ok1) {
            for (size_t r = 0u; r < nreg; ++r)
                out[r] = out[r] || tmp0[r] || tmp1[r];
            return true;
        }
        return false;
    }
    case nir_op_isub:
        return trace_scratch_addr_rec(alu->src[0].src.ssa, layout, out, path_vis, depth + 1);
    default:
        return false;
    }
}

bool trace_scratch_addr(nir_def *d, const nvair::ScratchLayoutInfo &layout, std::vector<bool> &out) {
    std::unordered_set<nir_def *> path_vis;
    return trace_scratch_addr_rec(d, layout, out, path_vis, 0);
}

// Forward intra-block constant-offset scratch stores and promote non-aliased constant
// scratch slots to function_temp variables in a fixed-point loop so NIR lowers them to SSA.
// Separating dynamic stores from dynamic loads allows constant-stored scratch pointers
// (e.g. stack-allocated pointer tables) to fold into constant offsets and eliminate SLM.
bool nvair_opt_promote_scratch_once(nir_shader *nir,
                                    const nvair::ScratchLayoutInfo *layout,
                                    bool allow_partial_promotion) {
    if (!nir || nir->scratch_size == 0u) {
        return false;
    }
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }

    bool any_progress = false;
    for (int iter = 0; iter < 4; ++iter) {
        bool fwd_progress = false;
        nir_foreach_block(block, impl) {
            struct KnownStore {
                uint32_t off;
                uint32_t bytes;
                nir_def *val;
            };
            std::vector<KnownStore> known;
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) {
                    continue;
                }
                nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                if (intrin->intrinsic == nir_intrinsic_store_scratch) {
                    if (!nir_src_is_const(intrin->src[1])) {
                        known.clear();
                        continue;
                    }
                    nir_def *val = intrin->src[0].ssa;
                    const uint32_t off = static_cast<uint32_t>(nir_src_as_uint(intrin->src[1]));
                    const uint32_t elem_bytes = val->bit_size / 8u;
                    const uint32_t total_bytes = val->num_components * std::max<uint32_t>(1u, elem_bytes);
                    known.erase(std::remove_if(known.begin(),
                                               known.end(),
                                               [&](const KnownStore &ks) {
                                                   return !(ks.off + ks.bytes <= off || off + total_bytes <= ks.off);
                                               }),
                                known.end());
                    const unsigned full_mask = (1u << val->num_components) - 1u;
                    if (val->bit_size >= 8u && nir_intrinsic_write_mask(intrin) == full_mask) {
                        known.push_back({off, total_bytes, val});
                    }
                } else if (intrin->intrinsic == nir_intrinsic_load_scratch) {
                    if (!nir_src_is_const(intrin->src[0]) || intrin->def.bit_size < 8u) {
                        continue;
                    }
                    const uint32_t off = static_cast<uint32_t>(nir_src_as_uint(intrin->src[0]));
                    const uint32_t bytes = intrin->def.num_components * (intrin->def.bit_size / 8u);
                    for (const auto &ks : known) {
                        if (ks.off == off &&
                            ks.bytes == bytes &&
                            ks.val->num_components == intrin->def.num_components &&
                            ks.val->bit_size == intrin->def.bit_size) {
                            nir_def_replace(&intrin->def, ks.val);
                            fwd_progress = true;
                            break;
                        }
                    }
                }
            }
        }
        if (!fwd_progress) {
            break;
        }
        any_progress = true;
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_dce(nir);
    }

    struct ScratchAccess {
        uint32_t off;
        uint32_t bytes;
        uint8_t comps;
        uint8_t bits;
        bool is_store;
        bool partial;
        nir_intrinsic_instr *intrin;
    };
    std::vector<ScratchAccess> accesses;
    std::vector<nir_def *> dyn_store_addrs;
    std::vector<nir_def *> dyn_load_addrs;
    nir_foreach_block(block, impl) {
        nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) {
                continue;
            }
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic == nir_intrinsic_store_scratch) {
                if (!nir_src_is_const(intrin->src[1])) {
                    dyn_store_addrs.push_back(intrin->src[1].ssa);
                    continue;
                }
                nir_def *val = intrin->src[0].ssa;
                const uint32_t off = static_cast<uint32_t>(nir_src_as_uint(intrin->src[1]));
                const uint32_t bytes = val->num_components * std::max<uint32_t>(1u, val->bit_size / 8u);
                const bool partial =
                    (val->bit_size < 8u) || (nir_intrinsic_write_mask(intrin) != ((1u << val->num_components) - 1u));
                accesses.push_back({off, bytes, val->num_components, val->bit_size, true, partial, intrin});
            } else if (intrin->intrinsic == nir_intrinsic_load_scratch) {
                if (!nir_src_is_const(intrin->src[0])) {
                    dyn_load_addrs.push_back(intrin->src[0].ssa);
                    continue;
                }
                const uint32_t off = static_cast<uint32_t>(nir_src_as_uint(intrin->src[0]));
                const uint32_t bytes = intrin->def.num_components * std::max<uint32_t>(1u, intrin->def.bit_size / 8u);
                const bool partial = (intrin->def.bit_size < 8u);
                accesses.push_back(
                    {off, bytes, intrin->def.num_components, intrin->def.bit_size, false, partial, intrin});
            }
        }
    }

    if (accesses.empty()) {
        if (dyn_store_addrs.empty() && dyn_load_addrs.empty()) {
            nir->scratch_size = 0u;
        }
        return any_progress;
    }

    if (!allow_partial_promotion && !dyn_store_addrs.empty()) {
        return any_progress;
    }

    auto compute_taint =
        [&](const std::vector<nir_def *> &dyn_addrs, std::vector<bool> &region_tainted, bool &all_tainted) {
            all_tainted = false;
            region_tainted.clear();
            if (dyn_addrs.empty()) {
                return;
            }
            if (!layout || layout->has_untracked_ptr || layout->regions.empty()) {
                all_tainted = true;
                return;
            }
            const size_t nreg = layout->regions.size();
            region_tainted.assign(nreg, false);
            size_t ever_dyn_count = 0u;
            size_t single_dyn_idx = 0u;
            for (size_t r = 0u; r < nreg; ++r) {
                if (layout->regions[r].ever_dynamic) {
                    ++ever_dyn_count;
                    single_dyn_idx = r;
                }
            }
            if (ever_dyn_count == 0u) {
                all_tainted = true;
                return;
            }
            if (ever_dyn_count == 1u) {
                region_tainted[single_dyn_idx] = true;
                return;
            }
            bool all_traced = true;
            for (nir_def *da : dyn_addrs) {
                if (!trace_scratch_addr(da, *layout, region_tainted)) {
                    all_traced = false;
                    break;
                }
            }
            if (!all_traced) {
                for (size_t r = 0u; r < nreg; ++r) {
                    if (layout->regions[r].ever_dynamic) {
                        region_tainted[r] = true;
                    }
                }
            }
        };

    std::vector<bool> store_tainted;
    bool store_all_tainted = false;
    compute_taint(dyn_store_addrs, store_tainted, store_all_tainted);
    if (store_all_tainted) {
        return any_progress;
    }

    std::vector<bool> load_tainted;
    bool load_all_tainted = false;
    compute_taint(dyn_load_addrs, load_tainted, load_all_tainted);

    auto overlaps_store_tainted = [&](uint32_t off, uint32_t bytes) -> bool {
        if (!layout || store_tainted.empty()) {
            return false;
        }
        for (size_t r = 0u; r < store_tainted.size(); ++r) {
            if (store_tainted[r] && !(off + bytes <= layout->regions[r].start || layout->regions[r].end <= off)) {
                return true;
            }
        }
        return false;
    };

    auto overlaps_load_tainted = [&](uint32_t off, uint32_t bytes) -> bool {
        if (load_all_tainted) {
            return true;
        }
        if (!layout || load_tainted.empty()) {
            return false;
        }
        for (size_t r = 0u; r < load_tainted.size(); ++r) {
            if (load_tainted[r] && !(off + bytes <= layout->regions[r].start || layout->regions[r].end <= off)) {
                return true;
            }
        }
        return false;
    };

    struct SlotInfo {
        uint32_t bytes = 0u;
        uint8_t comps = 0u;
        uint8_t bits = 0u;
        bool valid = true;
        bool has_load = false;
    };
    std::unordered_map<uint32_t, SlotInfo> slots;
    for (const auto &a : accesses) {
        const bool ok = !a.partial && !overlaps_store_tainted(a.off, a.bytes);
        auto it = slots.find(a.off);
        if (it == slots.end()) {
            slots[a.off] = SlotInfo {a.bytes, a.comps, a.bits, ok, !a.is_store};
        } else {
            if (!a.is_store) {
                it->second.has_load = true;
            }
            if (!ok || it->second.bytes != a.bytes || it->second.comps != a.comps || it->second.bits != a.bits) {
                it->second.valid = false;
                if (a.bytes > it->second.bytes) {
                    it->second.bytes = a.bytes;
                }
            }
        }
    }

    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    ranges.reserve(slots.size());
    for (const auto &kv : slots) {
        ranges.emplace_back(kv.first, kv.first + kv.second.bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 0; i < ranges.size(); ++i) {
        for (size_t j = i + 1; j < ranges.size() && ranges[j].first < ranges[i].second; ++j) {
            slots[ranges[i].first].valid = false;
            slots[ranges[j].first].valid = false;
        }
    }

    auto make_glsl_type = [](uint8_t comps, uint8_t bits) -> const glsl_type * {
        if (comps < 1u || comps > 4u) {
            return nullptr;
        }
        enum glsl_base_type bt = GLSL_TYPE_UINT;
        if (bits == 8u)
            bt = GLSL_TYPE_UINT8;
        else if (bits == 16u)
            bt = GLSL_TYPE_UINT16;
        else if (bits == 32u)
            bt = GLSL_TYPE_UINT;
        else if (bits == 64u)
            bt = GLSL_TYPE_UINT64;
        else
            return nullptr;
        return glsl_vector_type(bt, comps);
    };

    std::unordered_map<uint32_t, nir_variable *> promoted_vars;
    std::unordered_set<uint32_t> dead_store_slots;
    for (const auto &kv : slots) {
        if (!kv.second.valid) {
            continue;
        }
        const bool lt = overlaps_load_tainted(kv.first, kv.second.bytes);
        if (!kv.second.has_load) {
            if (!lt) {
                dead_store_slots.insert(kv.first);
            }
            continue;
        }
        const glsl_type *gt = make_glsl_type(kv.second.comps, kv.second.bits);
        if (!gt) {
            continue;
        }
        promoted_vars[kv.first] = nir_local_variable_create(impl, gt, "scratch_slot");
    }

    // Word-granularity Scratch SROA for overlapping or mixed-width constant-offset clusters.
    struct WordCluster {
        uint32_t w_start = 0u;
        uint32_t w_end = 0u;
        bool valid = true;
        bool has_load = false;
    };
    std::vector<WordCluster> word_clusters;
    {
        std::vector<std::pair<uint32_t, uint32_t>> raw_spans;
        for (const auto &a : accesses) {
            if (promoted_vars.count(a.off) || dead_store_slots.count(a.off)) {
                continue;
            }
            const uint32_t ws = a.off & ~3u;
            const uint32_t we = (a.off + a.bytes + 3u) & ~3u;
            raw_spans.emplace_back(ws, we);
        }
        std::sort(raw_spans.begin(), raw_spans.end());
        for (const auto &sp : raw_spans) {
            if (word_clusters.empty() || sp.first > word_clusters.back().w_end) {
                word_clusters.push_back({sp.first, sp.second, true, false});
            } else if (sp.second > word_clusters.back().w_end) {
                word_clusters.back().w_end = sp.second;
            }
        }
        for (auto &wc : word_clusters) {
            if (wc.w_end <= wc.w_start ||
                (wc.w_end - wc.w_start) > 1024u ||
                overlaps_store_tainted(wc.w_start, wc.w_end - wc.w_start)) {
                wc.valid = false;
                continue;
            }
            for (const auto &kv : promoted_vars) {
                const uint32_t s0 = kv.first;
                const uint32_t s1 = s0 + slots[s0].bytes;
                if (!(s1 <= wc.w_start || wc.w_end <= s0)) {
                    wc.valid = false;
                    break;
                }
            }
            for (uint32_t s0 : dead_store_slots) {
                const uint32_t s1 = s0 + slots[s0].bytes;
                if (!(s1 <= wc.w_start || wc.w_end <= s0)) {
                    wc.valid = false;
                    break;
                }
            }
        }
        for (const auto &a : accesses) {
            if (promoted_vars.count(a.off) || dead_store_slots.count(a.off)) {
                continue;
            }
            for (auto &wc : word_clusters) {
                if (wc.valid && a.off >= wc.w_start && a.off + a.bytes <= wc.w_end) {
                    if (!a.is_store) {
                        wc.has_load = true;
                    }
                    const uint32_t ebytes = std::max<uint32_t>(1u, a.bits / 8u);
                    const uint32_t req_align = std::min<uint32_t>(ebytes, 4u);
                    if (a.bits < 8u ||
                        (a.bits != 8u && a.bits != 16u && a.bits != 32u && a.bits != 64u) ||
                        (a.off & (req_align - 1u)) != 0u) {
                        wc.valid = false;
                    }
                    break;
                }
            }
        }
        for (auto &wc : word_clusters) {
            if (wc.valid && !wc.has_load && overlaps_load_tainted(wc.w_start, wc.w_end - wc.w_start)) {
                wc.valid = false;
            }
        }
    }

    std::unordered_map<uint32_t, nir_variable *> word_vars;
    for (const auto &wc : word_clusters) {
        if (!wc.valid || !wc.has_load) {
            continue;
        }
        for (uint32_t w = wc.w_start; w < wc.w_end; w += 4u) {
            word_vars[w] = nir_local_variable_create(impl, glsl_uint_type(), "scratch_w");
        }
    }

    auto find_valid_cluster = [&](uint32_t off, uint32_t bytes) -> const WordCluster * {
        for (const auto &wc : word_clusters) {
            if (wc.valid && off >= wc.w_start && off + bytes <= wc.w_end) {
                return &wc;
            }
        }
        return nullptr;
    };

    bool any_valid_cluster = false;
    for (const auto &wc : word_clusters) {
        if (wc.valid) {
            any_valid_cluster = true;
            break;
        }
    }
    if (promoted_vars.empty() && dead_store_slots.empty() && !any_valid_cluster) {
        return any_progress;
    }

    nir_builder b = nir_builder_create(impl);
    bool all_removed = true;
    uint32_t remaining_max_end = 0u;
    for (const auto &a : accesses) {
        if (dead_store_slots.count(a.off) && a.is_store) {
            nir_instr_remove(&a.intrin->instr);
            any_progress = true;
            continue;
        }
        auto vit = promoted_vars.find(a.off);
        if (vit != promoted_vars.end()) {
            b.cursor = nir_before_instr(&a.intrin->instr);
            if (a.is_store) {
                nir_store_var(&b, vit->second, a.intrin->src[0].ssa, (1u << a.comps) - 1u);
                if (!overlaps_load_tainted(a.off, a.bytes)) {
                    nir_instr_remove(&a.intrin->instr);
                    any_progress = true;
                } else {
                    all_removed = false;
                    remaining_max_end = std::max(remaining_max_end, a.off + a.bytes);
                }
            } else {
                nir_def *lv = nir_load_var(&b, vit->second);
                nir_def_replace(&a.intrin->def, lv);
                any_progress = true;
            }
            continue;
        }

        if (const WordCluster *wc = find_valid_cluster(a.off, a.bytes)) {
            b.cursor = nir_before_instr(&a.intrin->instr);
            const uint32_t ebytes = a.bits / 8u;
            if (a.is_store) {
                if (wc->has_load) {
                    nir_def *val = a.intrin->src[0].ssa;
                    const unsigned wmask = nir_intrinsic_write_mask(a.intrin);
                    for (unsigned c = 0u; c < a.comps; ++c) {
                        if ((wmask & (1u << c)) == 0u) {
                            continue;
                        }
                        nir_def *ev = (a.comps == 1u) ? val : nir_channel(&b, val, c);
                        const uint32_t coff = a.off + c * ebytes;
                        const uint32_t woff = coff & ~3u;
                        if (a.bits == 32u) {
                            nir_store_var(&b, word_vars[woff], ev, 1u);
                        } else if (a.bits == 64u) {
                            nir_store_var(&b, word_vars[woff], nir_unpack_64_2x32_split_x(&b, ev), 1u);
                            nir_store_var(&b, word_vars[woff + 4u], nir_unpack_64_2x32_split_y(&b, ev), 1u);
                        } else if (a.bits == 16u) {
                            nir_def *oldw = nir_load_var(&b, word_vars[woff]);
                            nir_def *lo = ((coff & 2u) == 0u) ? ev : nir_unpack_32_2x16_split_x(&b, oldw);
                            nir_def *hi = ((coff & 2u) == 0u) ? nir_unpack_32_2x16_split_y(&b, oldw) : ev;
                            nir_store_var(&b, word_vars[woff], nir_pack_32_2x16_split(&b, lo, hi), 1u);
                        } else {
                            nir_def *oldw = nir_load_var(&b, word_vars[woff]);
                            const unsigned sh = (coff & 3u) * 8u;
                            const uint32_t mask = ~(0xFFu << sh);
                            nir_def *ins = sh ? nir_ishl_imm(&b, nir_u2u32(&b, ev), sh) : nir_u2u32(&b, ev);
                            nir_store_var(&b, word_vars[woff], nir_ior(&b, nir_iand_imm(&b, oldw, mask), ins), 1u);
                        }
                    }
                }
                if (!overlaps_load_tainted(a.off, a.bytes)) {
                    nir_instr_remove(&a.intrin->instr);
                    any_progress = true;
                } else {
                    all_removed = false;
                    remaining_max_end = std::max(remaining_max_end, a.off + a.bytes);
                }
            } else {
                nir_def *elems[16] {};
                for (unsigned c = 0u; c < a.comps; ++c) {
                    const uint32_t coff = a.off + c * ebytes;
                    const uint32_t woff = coff & ~3u;
                    if (a.bits == 32u) {
                        elems[c] = nir_load_var(&b, word_vars[woff]);
                    } else if (a.bits == 64u) {
                        nir_def *lo = nir_load_var(&b, word_vars[woff]);
                        nir_def *hi = nir_load_var(&b, word_vars[woff + 4u]);
                        elems[c] = nir_pack_64_2x32_split(&b, lo, hi);
                    } else if (a.bits == 16u) {
                        nir_def *w = nir_load_var(&b, word_vars[woff]);
                        elems[c] =
                            ((coff & 2u) == 0u) ? nir_unpack_32_2x16_split_x(&b, w) : nir_unpack_32_2x16_split_y(&b, w);
                    } else {
                        nir_def *w = nir_load_var(&b, word_vars[woff]);
                        const unsigned sh = (coff & 3u) * 8u;
                        nir_def *s = sh ? nir_ushr_imm(&b, w, sh) : w;
                        elems[c] = nir_u2u8(&b, s);
                    }
                }
                nir_def *res = (a.comps == 1u) ? elems[0] : nir_vec(&b, elems, a.comps);
                nir_def_replace(&a.intrin->def, res);
                any_progress = true;
            }
            continue;
        }

        all_removed = false;
        remaining_max_end = std::max(remaining_max_end, a.off + a.bytes);
    }

    if (dyn_store_addrs.empty() && dyn_load_addrs.empty() && all_removed) {
        nir->scratch_size = 0u;
    } else if (!load_all_tainted && layout) {
        for (size_t r = 0u; r < layout->regions.size(); ++r) {
            const bool st = (r < store_tainted.size() && store_tainted[r]);
            const bool lt = (r < load_tainted.size() && load_tainted[r]);
            if (st || lt) {
                remaining_max_end = std::max(remaining_max_end, layout->regions[r].end);
            }
        }
        const uint32_t aligned_end = (remaining_max_end + 3u) & ~3u;
        if (aligned_end < nir->scratch_size) {
            nir->scratch_size = aligned_end;
        }
    }
    return any_progress;
}

// Shift surviving scratch accesses down when leading static regions were promoted to SSA,
// shrinking nir->scratch_size to fit on-chip SMEM scratch frames without altering alignment.
bool nvair_opt_compact_scratch(nir_shader *nir, nvair::ScratchLayoutInfo *layout) {
    if (!nir || nir->scratch_size < 16u || !layout || layout->has_untracked_ptr) {
        return false;
    }
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }
    const size_t nreg = layout->regions.size();

    std::vector<nir_intrinsic_instr *> ops;
    uint32_t min_live_off = nir->scratch_size;
    uint32_t max_live_end = 0u;
    std::vector<bool> live_regions(nreg, false);
    bool all_dyn_traced = true;

    nir_foreach_block(block, impl) {
        nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) {
                continue;
            }
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_scratch && intrin->intrinsic != nir_intrinsic_store_scratch) {
                continue;
            }
            ops.push_back(intrin);
            const bool is_store = (intrin->intrinsic == nir_intrinsic_store_scratch);
            const nir_src &off_src = is_store ? intrin->src[1] : intrin->src[0];
            if (nir_src_is_const(off_src)) {
                const uint32_t off = static_cast<uint32_t>(nir_src_as_uint(off_src));
                const unsigned bits = is_store ? intrin->src[0].ssa->bit_size : intrin->def.bit_size;
                const unsigned comps = is_store ? intrin->src[0].ssa->num_components : intrin->def.num_components;
                const uint32_t bytes = comps * std::max<uint32_t>(1u, bits / 8u);
                min_live_off = std::min(min_live_off, off);
                max_live_end = std::max(max_live_end, off + bytes);
            } else {
                if (!trace_scratch_addr(off_src.ssa, *layout, live_regions)) {
                    all_dyn_traced = false;
                }
            }
        }
    }

    if (ops.empty()) {
        nir->scratch_size = 0u;
        return true;
    }
    if (!all_dyn_traced) {
        return false;
    }
    for (size_t r = 0u; r < nreg; ++r) {
        if (live_regions[r]) {
            min_live_off = std::min(min_live_off, layout->regions[r].start);
            max_live_end = std::max(max_live_end, layout->regions[r].end);
        }
    }
    if (max_live_end <= min_live_off) {
        return false;
    }

    const uint32_t shift = min_live_off & ~15u;
    if (shift < 16u) {
        const uint32_t aligned_end = (max_live_end + 3u) & ~3u;
        if (aligned_end < nir->scratch_size) {
            nir->scratch_size = aligned_end;
            return true;
        }
        return false;
    }

    nir_builder b = nir_builder_create(impl);
    for (nir_intrinsic_instr *intrin : ops) {
        const bool is_store = (intrin->intrinsic == nir_intrinsic_store_scratch);
        nir_src &off_src = is_store ? intrin->src[1] : intrin->src[0];
        b.cursor = nir_before_instr(&intrin->instr);
        nir_def *new_off = nullptr;
        if (nir_src_is_const(off_src)) {
            const uint32_t old_off = static_cast<uint32_t>(nir_src_as_uint(off_src));
            new_off = nir_imm_intN_t(&b, old_off - shift, off_src.ssa->bit_size);
        } else {
            new_off = nir_iadd_imm(&b, off_src.ssa, -static_cast<int64_t>(shift));
        }
        nir_src_rewrite(&off_src, new_off);
        const uint32_t amul = nir_intrinsic_align_mul(intrin);
        if (amul > 16u) {
            const uint32_t aoff = nir_intrinsic_align_offset(intrin);
            nir_intrinsic_set_align(intrin, 16u, aoff & 15u);
        }
    }
    for (auto &reg : layout->regions) {
        if (reg.start >= shift) {
            reg.start -= shift;
            reg.end -= shift;
        } else {
            reg.start = 0u;
            reg.end = 0u;
            reg.ever_dynamic = false;
        }
    }
    nir->scratch_size = ((max_live_end - shift) + 3u) & ~3u;
    nir_opt_constant_folding(nir);
    nir_opt_algebraic(nir);
    nir_opt_dce(nir);
    return true;
}

bool nvair_opt_promote_scratch(nir_shader *nir, nvair::ScratchLayoutInfo *layout, bool allow_partial_promotion) {
    bool any = false;
    for (int round = 0; round < 4; ++round) {
        if (!nvair_opt_promote_scratch_once(nir, layout, allow_partial_promotion)) {
            break;
        }
        any = true;
        nir_lower_vars_to_ssa(nir);
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_dce(nir);
        nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);
        if (nir->scratch_size == 0u) {
            break;
        }
    }
    if (nir->scratch_size > 0u && nvair_opt_compact_scratch(nir, layout)) {
        any = true;
    }
    return any;
}

bool nvair_opt_promote_const_scratch_to_rodata(nir_shader *nir,
                                               nvair::ScratchLayoutInfo *layout,
                                               std::vector<uint8_t> *rodata) {
    if (!nir || !layout || layout->has_untracked_ptr || layout->regions.empty() || !rodata || nir->scratch_size == 0u) {
        return false;
    }
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }
    const size_t nreg = layout->regions.size();
    constexpr uint32_t kMaxConstRegionBytes = 65536u;

    struct ConstRegionCand {
        uint32_t start = 0u;
        uint32_t end = 0u;
        bool valid = false;
        bool has_store = false;
        std::vector<uint8_t> bytes;
        std::vector<uint8_t> state; // 0 = unwritten, 1 = unique const byte, 2 = conflict
        std::vector<nir_intrinsic_instr *> stores;
        std::vector<nir_intrinsic_instr *> dyn_loads;
        std::vector<nir_intrinsic_instr *> static_loads;
    };

    std::vector<ConstRegionCand> cands(nreg);
    size_t ever_dyn_count = 0u;
    size_t single_dyn_idx = 0u;
    for (size_t r = 0u; r < nreg; ++r) {
        const auto &reg = layout->regions[r];
        if (reg.ever_dynamic) {
            ++ever_dyn_count;
            single_dyn_idx = r;
        }
        if (reg.end > reg.start && (reg.end - reg.start) <= kMaxConstRegionBytes) {
            cands[r].start = reg.start;
            cands[r].end = reg.end;
            cands[r].valid = true;
        }
    }
    if (ever_dyn_count == 0u) {
        return false;
    }

    std::vector<nir_def *> dyn_store_addrs;
    std::vector<nir_intrinsic_instr *> static_stores;
    std::vector<nir_intrinsic_instr *> static_loads;
    std::vector<nir_intrinsic_instr *> dyn_loads;
    nir_foreach_block(block, impl) {
        nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) {
                continue;
            }
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic == nir_intrinsic_store_scratch) {
                if (nir_src_is_const(intrin->src[1])) {
                    static_stores.push_back(intrin);
                } else {
                    dyn_store_addrs.push_back(intrin->src[1].ssa);
                }
            } else if (intrin->intrinsic == nir_intrinsic_load_scratch) {
                if (nir_src_is_const(intrin->src[0])) {
                    static_loads.push_back(intrin);
                } else {
                    dyn_loads.push_back(intrin);
                }
            }
        }
    }
    if (dyn_loads.empty() && static_loads.empty()) {
        return false;
    }

    if (!dyn_store_addrs.empty()) {
        if (ever_dyn_count == 1u) {
            cands[single_dyn_idx].valid = false;
        } else {
            std::vector<bool> st_tainted(nreg, false);
            bool all_ok = true;
            for (nir_def *da : dyn_store_addrs) {
                if (!trace_scratch_addr(da, *layout, st_tainted)) {
                    all_ok = false;
                    break;
                }
            }
            for (size_t r = 0u; r < nreg; ++r) {
                if ((!all_ok && layout->regions[r].ever_dynamic) || st_tainted[r]) {
                    cands[r].valid = false;
                }
            }
        }
    }

    // Only promote regions whose dynamic loads resolve unambiguously to a single candidate region.
    std::vector<bool> has_any_load(nreg, false);
    for (nir_intrinsic_instr *intrin : dyn_loads) {
        const unsigned bits = intrin->def.bit_size;
        const unsigned comps = intrin->def.num_components;
        const bool bad_ty = (bits < 8u || bits > 64u || (bits & 7u) != 0u || comps == 0u || comps > 4u);
        const uint32_t access_bytes = bad_ty ? 0u : comps * (bits / 8u);
        std::vector<bool> lt(nreg, false);
        const bool traced = trace_scratch_addr(intrin->src[0].ssa, *layout, lt);
        size_t hit_cnt = 0u;
        size_t hit_r = 0u;
        if (traced) {
            for (size_t r = 0u; r < nreg; ++r) {
                if (lt[r]) {
                    ++hit_cnt;
                    hit_r = r;
                }
            }
        } else if (ever_dyn_count == 1u) {
            hit_cnt = 1u;
            hit_r = single_dyn_idx;
        }
        if (hit_cnt == 1u) {
            has_any_load[hit_r] = true;
            auto &c = cands[hit_r];
            if (bad_ty || !c.valid || access_bytes == 0u || access_bytes > (c.end - c.start)) {
                c.valid = false;
            } else {
                c.dyn_loads.push_back(intrin);
            }
        } else if (traced) {
            for (size_t r = 0u; r < nreg; ++r) {
                if (lt[r]) {
                    cands[r].valid = false;
                }
            }
        } else {
            for (size_t r = 0u; r < nreg; ++r) {
                if (layout->regions[r].ever_dynamic) {
                    cands[r].valid = false;
                }
            }
        }
    }

    for (size_t r = 0u; r < nreg; ++r) {
        if (!has_any_load[r]) {
            cands[r].valid = false;
        }
    }

    for (nir_intrinsic_instr *intrin : static_loads) {
        const uint64_t off = nir_src_as_uint(intrin->src[0]);
        const unsigned bits = intrin->def.bit_size;
        const unsigned comps = intrin->def.num_components;
        const uint64_t bytes = static_cast<uint64_t>(comps) * std::max<uint32_t>(1u, bits / 8u);
        if (off > UINT32_MAX - bytes) {
            continue;
        }
        for (size_t r = 0u; r < nreg; ++r) {
            auto &c = cands[r];
            if (!c.valid || off + bytes <= c.start || c.end <= off) {
                continue;
            }
            if (off < c.start || off + bytes > c.end || bits < 8u || bits > 64u || (bits & 7u) != 0u ||
                comps == 0u || comps > 4u) {
                c.valid = false;
            } else {
                c.static_loads.push_back(intrin);
            }
        }
    }

    // Because scratch starts uninitialized (undef), if every static store touching a byte of a
    // non-dynamically-stored region writes the exact same compile-time constant byte, every
    // well-defined read of that region yields that constant array regardless of CFG or loop nesting.
    for (nir_intrinsic_instr *intrin : static_stores) {
        const uint64_t off = nir_src_as_uint(intrin->src[1]);
        nir_def *val = intrin->src[0].ssa;
        const unsigned bits = val->bit_size;
        const unsigned comps = val->num_components;
        const uint64_t bytes = static_cast<uint64_t>(comps) * std::max<uint32_t>(1u, bits / 8u);
        if (off > UINT32_MAX - bytes) {
            continue;
        }
        for (size_t r = 0u; r < nreg; ++r) {
            auto &c = cands[r];
            if (!c.valid || off + bytes <= c.start || c.end <= off) {
                continue;
            }
            const nir_const_value *cvals = nir_src_as_const_value(intrin->src[0]);
            if (!cvals || off < c.start || off + bytes > c.end || bits < 8u || bits > 64u || (bits & 7u) != 0u) {
                c.valid = false;
                continue;
            }
            if (c.bytes.empty()) {
                const uint32_t sz = c.end - c.start;
                c.bytes.assign(sz, 0u);
                c.state.assign(sz, 0u);
            }
            const unsigned ebytes = bits / 8u;
            const unsigned wmask = nir_intrinsic_write_mask(intrin);
            for (unsigned ci = 0u; ci < comps && c.valid; ++ci) {
                if ((wmask & (1u << ci)) == 0u) {
                    continue;
                }
                const uint64_t cv = nir_const_value_as_uint(cvals[ci], bits);
                for (unsigned bi = 0u; bi < ebytes; ++bi) {
                    const uint32_t pos = (off - c.start) + ci * ebytes + bi;
                    const uint8_t bv = static_cast<uint8_t>((cv >> (bi * 8u)) & 0xffu);
                    if (c.state[pos] == 0u) {
                        c.bytes[pos] = bv;
                        c.state[pos] = 1u;
                    } else if (c.bytes[pos] != bv) {
                        c.state[pos] = 2u;
                        c.valid = false;
                        break;
                    }
                }
            }
            c.has_store = true;
            c.stores.push_back(intrin);
        }
    }

    nir_builder entry_b = nir_builder_at(nir_before_impl(impl));
    nir_builder b = nir_builder_create(impl);
    nir_def *rodata_base = nullptr;
    auto get_rodata_base = [&]() -> nir_def * {
        if (!rodata_base) {
            _nir_ldc_nv_indices idx {};
            idx.align_mul = 8u;
            idx.access = ACCESS_CAN_REORDER;
            rodata_base = _nir_build_ldc_nv(&entry_b,
                                            1u,
                                            64u,
                                            nir_imm_int(&entry_b, NV_ROOT_CBUF_INDEX),
                                            nir_imm_int(&entry_b, static_cast<int>(NV_ROOT_CBUF_RODATA_VA_OFFSET)),
                                            idx);
        }
        return rodata_base;
    };

    bool progress = false;
    for (size_t r = 0u; r < nreg; ++r) {
        auto &c = cands[r];
        if (!c.valid || !c.has_store || c.dyn_loads.empty()) {
            continue;
        }
        const uint32_t sz = c.end - c.start;
        const size_t aligned = (rodata->size() + 15u) & ~size_t(15u);
        const uint32_t ro_off = static_cast<uint32_t>(aligned);
        const size_t padded_sz = (static_cast<size_t>(sz) + 3u) & ~size_t(3u);
        rodata->resize(aligned + padded_sz, 0u);
        std::memcpy(rodata->data() + aligned, c.bytes.data(), sz);

        nir_def *rbase = get_rodata_base();
        for (nir_intrinsic_instr *intrin : c.dyn_loads) {
            b.cursor = nir_before_instr(&intrin->instr);
            const unsigned bits = intrin->def.bit_size;
            const unsigned comps = intrin->def.num_components;
            const uint32_t access_bytes = comps * (bits / 8u);
            const uint32_t max_rel = sz - access_bytes;
            nir_def *orig = intrin->src[0].ssa;
            nir_def *addr32 = (orig->bit_size == 32u) ? orig : nir_u2u32(&b, orig);
            nir_def *rel = (c.start == 0u) ? addr32 : nir_iadd_imm(&b, addr32, -static_cast<int64_t>(c.start));
            nir_def *clamped =
                (max_rel == 0u) ? nir_imm_int(&b, 0) : nir_umin(&b, rel, nir_imm_int(&b, static_cast<int>(max_rel)));
            nir_def *gbase = (ro_off > 0u) ? nir_iadd_imm(&b, rbase, static_cast<int64_t>(ro_off)) : rbase;
            nir_def *gaddr = (max_rel == 0u) ? gbase : nir_iadd(&b, gbase, nir_u2u64(&b, clamped));

            const uint32_t orig_amul = nir_intrinsic_has_align_mul(intrin) ? nir_intrinsic_align_mul(intrin) : 1u;
            const uint32_t orig_aoff = nir_intrinsic_has_align_offset(intrin) ? nir_intrinsic_align_offset(intrin) : 0u;
            uint32_t al = (orig_amul == 0u || orig_aoff != 0u) ? 1u : std::min<uint32_t>(orig_amul, 16u);
            while (al > 1u && (((c.start & (al - 1u)) != 0u) || ((max_rel & (al - 1u)) != 0u))) {
                al >>= 1u;
            }
            if (max_rel == 0u) {
                al = 16u;
            }

            nir_intrinsic_instr *gload = nir_intrinsic_instr_create(nir, nir_intrinsic_load_global_constant);
            gload->num_components = static_cast<uint8_t>(comps);
            gload->src[0] = nir_src_for_ssa(gaddr);
            nir_intrinsic_set_align(gload, al, 0u);
            nir_intrinsic_set_access(gload, static_cast<gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
            nir_def_init(&gload->instr, &gload->def, comps, bits);
            nir_builder_instr_insert(&b, &gload->instr);
            nir_def_replace(&intrin->def, &gload->def);
        }
        for (nir_intrinsic_instr *intrin : c.static_loads) {
            b.cursor = nir_before_instr(&intrin->instr);
            const uint32_t off = static_cast<uint32_t>(nir_src_as_uint(intrin->src[0])) - c.start;
            const unsigned bits = intrin->def.bit_size;
            const unsigned comps = intrin->def.num_components;
            const unsigned ebytes = bits / 8u;
            nir_load_const_instr *lc = nir_load_const_instr_create(nir, comps, bits);
            for (unsigned ci = 0u; ci < comps; ++ci) {
                uint64_t v = 0u;
                std::memcpy(&v, c.bytes.data() + off + ci * ebytes, ebytes);
                lc->value[ci] = nir_const_value_for_uint(v, bits);
            }
            nir_builder_instr_insert(&b, &lc->instr);
            nir_def_replace(&intrin->def, &lc->def);
        }
        for (nir_intrinsic_instr *intrin : c.stores) {
            nir_instr_remove(&intrin->instr);
        }
        layout->regions[r].ever_dynamic = false;
        progress = true;
    }

    if (progress) {
        nir_progress(true, impl, nir_metadata_control_flow);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_dce(nir);
        bool any_scratch = false;
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type == nir_instr_type_intrinsic) {
                    const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
                    if (op == nir_intrinsic_load_scratch || op == nir_intrinsic_store_scratch) {
                        any_scratch = true;
                        break;
                    }
                }
            }
            if (any_scratch) {
                break;
            }
        }
        if (!any_scratch) {
            nir->scratch_size = 0u;
        } else {
            nvair_opt_compact_scratch(nir, layout);
        }
    }
    return progress;
}

static nir_def *operandWithImmediate(nir_def *def, nir_op op, uint32_t immediate) {
    nir_alu_instr *alu = nir_def_as_alu_or_null(def);
    if (!alu || alu->op != op || def->num_components != 1u || def->bit_size != 32u) {
        return nullptr;
    }
    for (unsigned i = 0u; i < (op == nir_op_iadd ? 2u : 1u); ++i) {
        const nir_src src = alu->src[1u - i].src;
        const nir_src other = alu->src[i].src;
        if (src.ssa->num_components == 1u &&
            other.ssa->num_components == 1u &&
            nir_src_is_const(src) &&
            nir_src_as_uint(src) == immediate) {
            return other.ssa;
        }
    }
    return nullptr;
}

static bool usesPrivateWordStack(const std::vector<nir_intrinsic_instr *> &ops) {
    nir_def *depth = nullptr;
    bool pushed = false;
    bool popped = false;
    for (const auto *op : ops) {
        const bool store = op->intrinsic == nir_intrinsic_store_scratch;
        const nir_def *value = store ? op->src[0].ssa : &op->def;
        if (value->bit_size != 32u ||
            value->num_components != 1u ||
            (store && nir_intrinsic_write_mask(op) != 1u) ||
            (nir_intrinsic_has_access(op) && nir_intrinsic_access(op) != 0)) {
            return false;
        }
        nir_def *offset = op->src[store ? 1 : 0].ssa;
        if (nir_def *relative = operandWithImmediate(offset, nir_op_iadd, 0u)) {
            offset = relative;
        }
        nir_def *index = operandWithImmediate(offset, nir_op_ishl, 2u);
        if (!index) {
            return false;
        }
        // All word stores use one loop cursor and all reads use its preceding slot.
        nir_def *cursor = store ? index : operandWithImmediate(index, nir_op_iadd, UINT32_MAX);
        if (!cursor || !nir_def_is_phi(cursor) || (depth && cursor != depth)) {
            return false;
        }
        depth = cursor;
        pushed |= store;
        popped |= !store;
    }
    return pushed && popped && nir_get_loop_from_first_loop_block(nir_def_instr(depth)->block);
}

static bool mergeScratchStores(nir_intrinsic_instr *left, nir_intrinsic_instr *right) {
    if (left->intrinsic != nir_intrinsic_store_scratch ||
        right->intrinsic != nir_intrinsic_store_scratch ||
        left->src[1].ssa != right->src[1].ssa ||
        left->src[0].ssa->num_components != right->src[0].ssa->num_components ||
        left->src[0].ssa->bit_size != right->src[0].ssa->bit_size ||
        nir_intrinsic_write_mask(left) != nir_intrinsic_write_mask(right) ||
        nir_intrinsic_align_mul(left) != nir_intrinsic_align_mul(right) ||
        nir_intrinsic_align_offset(left) != nir_intrinsic_align_offset(right)) {
        return false;
    }
    auto *parent = left->instr.block->cf_node.parent;
    if (!parent || parent->type != nir_cf_node_if) {
        return false;
    }
    auto *branch = nir_cf_node_as_if(parent);
    if (!exec_list_is_singular(&branch->then_list) ||
        !exec_list_is_singular(&branch->else_list) ||
        left->instr.block != nir_if_first_then_block(branch) ||
        right->instr.block != nir_if_first_else_block(branch) ||
        !exec_list_is_singular(&left->instr.block->instr_list) ||
        !exec_list_is_singular(&right->instr.block->instr_list)) {
        return false;
    }

    // One store at the join avoids duplicating the dynamic register and shared-memory selection.
    nir_builder b = nir_builder_at(nir_after_cf_node_and_phis(parent));
    nir_src_rewrite(&left->src[0], nir_if_phi(&b, left->src[0].ssa, right->src[0].ssa));
    nir_instr_move(b.cursor, &left->instr);
    nir_instr_remove(&right->instr);
    return true;
}

// Lower bounded dynamic per-thread scratch in compute shaders with zero shared memory usage
// into bank-conflict-free stride-32 warp-interleaved SMEM; fail-closed to SLM otherwise.
bool nvair_opt_lower_scratch_to_smem(nir_shader *nir,
                                     const struct nv_device_info &dev,
                                     const NVAirReflection &refl,
                                     const NVAirCompileOptions *opts,
                                     uint16_t *out_smem_scratch_per_thread,
                                     bool split_stack,
                                     uint32_t *stack_accesses) {
    if (out_smem_scratch_per_thread) {
        *out_smem_scratch_per_thread = 0u;
    }
    // On SM80+/Ada, SMEM and L1 data cache share the same 128 KiB SRAM per SM.
    // Lowering >=128B per-thread scratch (e.g. BVH stacks) into SMEM shrinks L1 cache and
    // cuts warp occupancy. Cap SM80+ SMEM scratch at 64B/thread by default (NVMTL_MAX_SMEM_SCRATCH).
    const uint32_t sm_max_smem = (dev.sm_smem_size_count > 0u)
                                     ? static_cast<uint32_t>(dev.sm_smem_sizes_kB[dev.sm_smem_size_count - 1u]) * 1024u
                                     : 65536u;
    const uint32_t warp_divisor = (sm_max_smem >= 98304u) ? 6u : 8u;
    uint32_t max_frame_bytes =
        (dev.sm >= 80u) ? 64u : std::min<uint32_t>(1024u, ((sm_max_smem / warp_divisor) / 32u) & ~3u);
    if (const char *capEnv = std::getenv("NVMTL_MAX_SMEM_SCRATCH")) {
        if (capEnv[0] != '\0') {
            max_frame_bytes = static_cast<uint32_t>(std::strtoul(capEnv, nullptr, 0));
        }
    }
    const uint32_t probe_max_bytes =
        (dev.sm >= 80u || split_stack) ? std::max<uint32_t>(max_frame_bytes, std::min<uint32_t>(128u, max_frame_bytes * 2u))
                                       : max_frame_bytes;
    if (!nir ||
        nir->info.stage != MESA_SHADER_COMPUTE ||
        nir->scratch_size == 0u ||
        nir->scratch_size > probe_max_bytes ||
        nir->info.shared_size != 0u) {
        return false;
    }
    if (opts && (opts->disable_smem_scratch || opts->disable_hw_cbufs)) {
        return false;
    }
    for (uint32_t i = 0u; i < refl.num_bindings; ++i) {
        if (refl.bindings[i].kind == NVAIR_BINDING_THREADGROUP) {
            return false;
        }
    }

    uint32_t frame_bytes = (nir->scratch_size + 3u) & ~3u;
    const bool probe_only = (!split_stack && frame_bytes > max_frame_bytes);
    const uint32_t budget_frame_bytes = (split_stack || probe_only) ? ((frame_bytes + 1u) / 2u) : frame_bytes;
    const uint32_t max_tg_mem = std::min<uint32_t>(65280u, static_cast<uint32_t>(dev.max_smem_per_wg_kB) * 1024u);
    const uint32_t fixed_wg_threads = !nir->info.workgroup_size_variable
                                          ? (static_cast<uint32_t>(nir->info.workgroup_size[0]) *
                                             static_cast<uint32_t>(nir->info.workgroup_size[1]) *
                                             static_cast<uint32_t>(nir->info.workgroup_size[2]))
                                          : 0u;
    if (!nir->info.workgroup_size_variable) {
        const uint32_t aligned_threads = (fixed_wg_threads + 31u) & ~31u;
        const uint32_t wg_smem = aligned_threads * budget_frame_bytes;
        const uint32_t wg_warps = aligned_threads / 32u;
        if (aligned_threads == 0u || wg_smem > max_tg_mem) {
            return false;
        }
        const uint32_t resident_wgs = wg_smem ? (sm_max_smem / wg_smem) : 0u;
        if (resident_wgs == 0u || (wg_warps < 8u && resident_wgs * wg_warps < 8u)) {
            return false;
        }
    } else if (32u * budget_frame_bytes > max_tg_mem) {
        return false;
    }

    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }

    std::vector<nir_intrinsic_instr *> ops;
    nir_foreach_block(block, impl) {
        nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) {
                continue;
            }
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_scratch && intrin->intrinsic != nir_intrinsic_store_scratch) {
                continue;
            }
            const bool is_store = (intrin->intrinsic == nir_intrinsic_store_scratch);
            const unsigned bits = is_store ? intrin->src[0].ssa->bit_size : intrin->def.bit_size;
            const unsigned comps = is_store ? intrin->src[0].ssa->num_components : intrin->def.num_components;
            const uint32_t amul = nir_intrinsic_align_mul(intrin);
            const uint32_t aoff = nir_intrinsic_align_offset(intrin);
            if (comps < 1u || comps > 4u || (bits != 8u && bits != 16u && bits != 32u && bits != 64u)) {
                return false;
            }
            if ((bits == 32u || bits == 64u) && (amul < 4u || (aoff & 3u) != 0u)) {
                return false;
            }
            if (bits == 16u && (amul < 2u || (aoff & 1u) != 0u)) {
                return false;
            }
            ops.push_back(intrin);
        }
    }
    if (ops.empty()) {
        return false;
    }

    if (impl->structured) {
        size_t kept = 0;
        for (auto *op : ops) {
            if (!kept || !mergeScratchStores(ops[kept - 1], op)) {
                ops[kept++] = op;
            }
        }
        nir_progress(kept != ops.size(), impl, nir_metadata_control_flow);
        ops.resize(kept);
    }

    const uint32_t private_bytes = frame_bytes;
    nir_variable *upper = nullptr;
    uint32_t detected_stack_accesses = 0u;
    if (impl->structured &&
        frame_bytes >= 64u &&
        frame_bytes <= 128u &&
        frame_bytes % 8u == 0u &&
        usesPrivateWordStack(ops)) {
        detected_stack_accesses = static_cast<uint32_t>(ops.size());
        if (stack_accesses) {
            *stack_accesses = detected_stack_accesses;
        }
    }
    if (probe_only) {
        return false;
    }
    if (split_stack) {
        if (!detected_stack_accesses || (frame_bytes / 2u) > max_frame_bytes) {
            return false;
        }
        frame_bytes /= 2u;
        upper = nir_local_variable_create(impl, glsl_array_type(glsl_uint_type(), frame_bytes / 4u, 0), nullptr);
    }

    nir_builder b = nir_builder_create(impl);
    b.cursor = nir_before_impl(impl);
    nir_def *thread_base = nullptr;
    if (fixed_wg_threads > 0u && fixed_wg_threads <= 32u) {
        thread_base = nir_ishl_imm(&b, nir_load_subgroup_invocation(&b), 2);
    } else {
        nir_def *tid = nir_load_local_invocation_index(&b);
        nir_def *warp_id = nir_ushr_imm(&b, tid, 5);
        nir_def *lane_id = nir_iand_imm(&b, tid, 31);
        thread_base = nir_iadd(&b, nir_imul_imm(&b, warp_id, 32u * frame_bytes), nir_ishl_imm(&b, lane_id, 2));
    }

    auto emit_smem_addr = [&](bool base_is_const,
                              uint32_t base_cval,
                              nir_def *base_off,
                              uint32_t delta,
                              uint32_t access_bytes,
                              uint32_t align_mul,
                              uint32_t align_off) -> nir_def * {
        const uint32_t max_off = (frame_bytes > access_bytes) ? (frame_bytes - access_bytes) : 0u;
        if (base_is_const) {
            const uint32_t coff = std::min<uint32_t>(base_cval + delta, max_off);
            const uint32_t soff = ((coff & ~3u) << 5) | (coff & 3u);
            return soff ? nir_iadd_imm(&b, thread_base, static_cast<int64_t>(soff)) : thread_base;
        }
        nir_def *eoff = delta ? nir_iadd_imm(&b, base_off, static_cast<int64_t>(delta)) : base_off;
        // Clamp dynamic scratch offsets to the warp's SMEM frame so OOB indexing
        // cannot jump 32x past QMD.SHARED_MEMORY_SIZE and raise an SM warp fault.
        nir_def *safe_off = nir_umin(&b, eoff, nir_imm_int(&b, static_cast<int32_t>(max_off)));
        if (align_mul >= 4u && ((align_off + delta) & 3u) == 0u && (max_off & 3u) == 0u) {
            return nir_iadd(&b, thread_base, nir_ishl_imm(&b, safe_off, 5));
        }
        nir_def *word_off = nir_iand_imm(&b, safe_off, ~3u);
        nir_def *byte_in_word = nir_iand_imm(&b, safe_off, 3u);
        return nir_iadd(&b, nir_iadd(&b, thread_base, nir_ishl_imm(&b, word_off, 5)), byte_in_word);
    };

    auto emit_store_shared_scalar = [&](nir_def *val, nir_def *addr, uint32_t align) {
        nir_intrinsic_instr *st = nir_intrinsic_instr_create(b.shader, nir_intrinsic_store_shared);
        st->num_components = 1;
        st->src[0] = nir_src_for_ssa(val);
        st->src[1] = nir_src_for_ssa(addr);
        nir_intrinsic_set_base(st, 0);
        nir_intrinsic_set_write_mask(st, 1u);
        nir_intrinsic_set_align(st, align, 0);
        nir_builder_instr_insert(&b, &st->instr);
    };
    auto emit_load_shared_scalar = [&](unsigned bits, nir_def *addr, uint32_t align) -> nir_def * {
        nir_intrinsic_instr *ld = nir_intrinsic_instr_create(b.shader, nir_intrinsic_load_shared);
        ld->num_components = 1;
        ld->src[0] = nir_src_for_ssa(addr);
        nir_intrinsic_set_base(ld, 0);
        nir_intrinsic_set_align(ld, align, 0);
        nir_def_init(&ld->instr, &ld->def, 1, bits);
        nir_builder_instr_insert(&b, &ld->instr);
        return &ld->def;
    };

    for (nir_intrinsic_instr *intrin : ops) {
        b.cursor = nir_before_instr(&intrin->instr);
        const bool is_store = (intrin->intrinsic == nir_intrinsic_store_scratch);
        const uint32_t amul = nir_intrinsic_align_mul(intrin);
        const uint32_t aoff = nir_intrinsic_align_offset(intrin);
        const nir_src &off_src = is_store ? intrin->src[1] : intrin->src[0];
        const bool base_is_const = nir_src_is_const(off_src);
        const uint32_t base_cval = base_is_const ? static_cast<uint32_t>(nir_src_as_uint(off_src)) : 0u;
        nir_def *raw_off = off_src.ssa;
        nir_def *base_off = (!base_is_const && raw_off->bit_size != 32u) ? nir_u2u32(&b, raw_off) : raw_off;
        if (upper) {
            nir_def *off = nir_umin(&b, base_off, nir_imm_int(&b, private_bytes - 4u));
            nir_def *is_upper = nir_uge(&b, off, nir_imm_int(&b, frame_bytes));
            nir_if *region = nir_push_if(&b, is_upper);
            nir_def *reg_idx = nir_ushr_imm(&b, nir_iadd_imm(&b, off, -static_cast<int>(frame_bytes)), 2);
            nir_def *reg_value = nullptr;
            if (is_store) {
                nir_store_array_var(&b, upper, reg_idx, intrin->src[0].ssa, 1u);
            } else {
                reg_value = nir_load_array_var(&b, upper, reg_idx);
            }
            nir_push_else(&b, region);
            nir_def *addr = nir_iadd(&b, thread_base, nir_ishl_imm(&b, off, 5));
            nir_def *shared_value = nullptr;
            if (is_store) {
                emit_store_shared_scalar(intrin->src[0].ssa, addr, 4u);
            } else {
                shared_value = emit_load_shared_scalar(32u, addr, 4u);
            }
            nir_pop_if(&b, region);
            if (!is_store) {
                nir_def_rewrite_uses(&intrin->def, nir_if_phi(&b, reg_value, shared_value));
            }
            nir_instr_remove(&intrin->instr);
            continue;
        }
        if (is_store) {
            nir_def *val = intrin->src[0].ssa;
            const unsigned bits = val->bit_size;
            const unsigned comps = val->num_components;
            const unsigned wmask = nir_intrinsic_write_mask(intrin);
            const uint32_t ebytes = bits / 8u;
            for (unsigned c = 0u; c < comps; ++c) {
                if ((wmask & (1u << c)) == 0u) {
                    continue;
                }
                nir_def *ev = (comps == 1u) ? val : nir_channel(&b, val, c);
                const uint32_t delta = c * ebytes;
                if (bits == 64u) {
                    nir_def *lo = nir_unpack_64_2x32_split_x(&b, ev);
                    nir_def *hi = nir_unpack_64_2x32_split_y(&b, ev);
                    emit_store_shared_scalar(
                        lo, emit_smem_addr(base_is_const, base_cval, base_off, delta, 4u, amul, aoff), 4u);
                    emit_store_shared_scalar(
                        hi, emit_smem_addr(base_is_const, base_cval, base_off, delta + 4u, 4u, amul, aoff), 4u);
                } else {
                    emit_store_shared_scalar(
                        ev, emit_smem_addr(base_is_const, base_cval, base_off, delta, ebytes, amul, aoff), ebytes);
                }
            }
            nir_instr_remove(&intrin->instr);
        } else {
            const unsigned bits = intrin->def.bit_size;
            const unsigned comps = intrin->def.num_components;
            const uint32_t ebytes = bits / 8u;
            nir_def *elems[4] {};
            for (unsigned c = 0u; c < comps; ++c) {
                const uint32_t delta = c * ebytes;
                if (bits == 64u) {
                    nir_def *lo = emit_load_shared_scalar(
                        32u, emit_smem_addr(base_is_const, base_cval, base_off, delta, 4u, amul, aoff), 4u);
                    nir_def *hi = emit_load_shared_scalar(
                        32u, emit_smem_addr(base_is_const, base_cval, base_off, delta + 4u, 4u, amul, aoff), 4u);
                    elems[c] = nir_pack_64_2x32_split(&b, lo, hi);
                } else {
                    elems[c] = emit_load_shared_scalar(
                        bits, emit_smem_addr(base_is_const, base_cval, base_off, delta, ebytes, amul, aoff), ebytes);
                }
            }
            nir_def *res = (comps == 1u) ? elems[0] : nir_vec(&b, elems, comps);
            nir_def_replace(&intrin->def, res);
        }
    }

    if (upper) {
        nir_progress(true, impl, nir_metadata_none);
        struct set *upper_only = _mesa_pointer_set_create(nullptr);
        _mesa_set_add(upper_only, upper);
        nir_lower_indirect_var_derefs_to_if_else_trees(nir, upper_only);
        _mesa_set_destroy(upper_only, nullptr);
        nir_lower_vars_to_ssa(nir);
        nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);
        nir_opt_dce(nir);
    }
    nir->scratch_size = 0u;
    if (!nir->info.workgroup_size_variable) {
        nir->info.shared_size = ((fixed_wg_threads + 31u) & ~31u) * frame_bytes;
    } else {
        nir->info.shared_size = 32u * frame_bytes;
    }
    if (out_smem_scratch_per_thread) {
        *out_smem_scratch_per_thread = static_cast<uint16_t>(frame_bytes);
    }
    return true;
}

static nir_if *read_loop_exit(nir_loop *loop) {
    if (nir_loop_has_continue_construct(loop))
        return nullptr;
    nir_block *head = nir_loop_first_block(loop);
    nir_block *tail = nir_loop_last_block(loop);
    nir_if *test = nir_block_get_following_if(head);
    if (!test ||
        nir_cf_node_next(&test->cf_node) != &tail->cf_node ||
        !exec_list_is_empty(&tail->instr_list) ||
        !nir_cf_list_is_empty_block(&test->else_list) ||
        !exec_list_is_singular(&test->then_list)) {
        return nullptr;
    }
    auto *stop = nir_if_first_then_block(test);
    if (!exec_list_is_singular(&stop->instr_list) ||
        !nir_block_ends_in_jump(stop) ||
        nir_instr_as_jump(nir_block_last_instr(stop))->type != nir_jump_break) {
        return nullptr;
    }

    return test;
}

static unsigned strip_mine_width(nir_loop *loop, bool &arithmetic) {
    if (loop->control != nir_loop_control_none || !read_loop_exit(loop))
        return 0;
    nir_block *head = nir_loop_first_block(loop);
    unsigned cost = 0;
    unsigned phis = 0;
    unsigned reads = 0;
    unsigned read_bits = 0;
    unsigned tex_ops = 0;
    nir_def *value = nullptr;
    nir_foreach_instr(instr, head) {
        ++cost;
        if (instr->type == nir_instr_type_intrinsic) {
            auto *intrin = nir_instr_as_intrinsic(instr);
            if ((intrin->intrinsic != nir_intrinsic_load_global_constant &&
                 intrin->intrinsic != nir_intrinsic_load_global_nv) ||
                !(nir_intrinsic_access(intrin) & ACCESS_CAN_REORDER) ||
                (nir_intrinsic_access(intrin) & (ACCESS_VOLATILE | ACCESS_COHERENT))) {
                return 0;
            }
            ++reads;
            value = &intrin->def;
            read_bits += value->num_components * value->bit_size;
        } else if (instr->type == nir_instr_type_tex) {
            auto *tex = nir_instr_as_tex(instr);
            if (tex->is_sparse ||
                (tex->op != nir_texop_tex && tex->op != nir_texop_txl && tex->op != nir_texop_txf &&
                 tex->op != nir_texop_txf_ms && tex->op != nir_texop_txd)) {
                return 0;
            }
            ++tex_ops;
            if (tex_ops > 2u) {
                return 0;
            }
        } else if (instr->type == nir_instr_type_phi) {
            ++phis;
        } else if (instr->type != nir_instr_type_alu && instr->type != nir_instr_type_load_const) {
            return 0;
        }
    }
    arithmetic = (reads == 0u && tex_ops == 0u);
    if (arithmetic) {
        // Amortize the backedge of a short recurrence, keeping the cloned body within the two-way read budget.
        return phis >= 2u && cost <= 13u ? 4u : 0u;
    }
    if (tex_ops > 0u) {
        if (cost > 36u || reads + tex_ops > 4u) {
            return 0;
        }
        return (tex_ops == 1u && reads == 0u && cost <= 24u) ? 4u : 2u;
    }
    // Packed inputs may expand to several scalar conversions after NIR scalarization.
    const bool pair = reads == 2 && read_bits <= 64;
    const bool predicated = reads == 1 && nir_def_as_intrinsic(value)->intrinsic == nir_intrinsic_load_global_nv;
    if (cost > (pair ? 40u : predicated ? 32u : 26u)) {
        return 0;
    }
    // Overlap independent reads in scalar scans with multiple comparison chains.
    if (reads == 1 && value->num_components == 1 && value->bit_size == 32) {
        unsigned comparisons = 0;
        nir_foreach_use(use, value) {
            if (nir_src_is_if(use)) {
                continue;
            }
            nir_instr *user = nir_src_use_instr(use);
            if (user->block == head &&
                user->type == nir_instr_type_alu &&
                nir_alu_instr_is_comparison(nir_instr_as_alu(user))) {
                ++comparisons;
            }
        }
        if (comparisons >= 2) {
            return 8;
        }
    }
    return pair ? 4 : 2;
}

static nir_def *read_loop_distance(nir_builder *b, nir_def *first, nir_def *bound) {
    auto *lo = nir_def_as_alu_or_null(first);
    auto *hi = nir_def_as_alu_or_null(bound);
    // Cancel the common lane offset modulo 2^32 so equal trip counts stay uniform across the warp.
    if (lo && hi && hi->op == nir_op_iadd && (lo->op == nir_op_iadd || lo->op == nir_op_isub)) {
        for (unsigned i = 0; i < (lo->op == nir_op_isub ? 1u : 2u); ++i) {
            for (unsigned j = 0; j < 2; ++j) {
                if (nir_alu_srcs_equal(lo, hi, i, j)) {
                    auto *x = nir_ssa_for_alu_src(b, hi, 1 - j);
                    auto *y = nir_ssa_for_alu_src(b, lo, 1 - i);
                    return lo->op == nir_op_isub ? nir_iadd(b, x, y) : nir_isub(b, x, y);
                }
            }
        }
    }
    return nir_isub(b, bound, first);
}

static bool entry_orders_bounds(nir_loop *loop, nir_op op, nir_def *first, nir_def *bound) {
    auto *parent = loop->cf_node.parent;
    if (!parent || parent->type != nir_cf_node_if)
        return false;
    auto *guard = nir_cf_node_as_if(parent);
    auto *cmp = nir_def_as_alu_or_null(guard->condition.ssa);
    if (!cmp)
        return false;
    auto *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
    if (nir_if_first_then_block(guard) == pre) {
        if (cmp->op != op)
            return false;
    } else if (nir_if_first_else_block(guard) == pre) {
        if (cmp->op != (op == nir_op_ige ? nir_op_ilt : nir_op_ult))
            return false;
    } else {
        return false;
    }
    return nir_alu_src_is_trivial_ssa(&cmp->src[0], 1) &&
           nir_alu_src_is_trivial_ssa(&cmp->src[1], 1) &&
           cmp->src[0].src.ssa == bound &&
           cmp->src[1].src.ssa == first;
}

static nir_def *loop_backedges(nir_builder *b, nir_loop *loop, bool arithmetic, nir_def **stride) {
    nir_block *head = nir_loop_first_block(loop);
    nir_block *tail = nir_loop_last_block(loop);
    nir_if *test = nir_block_get_following_if(head);
    auto *cmp = nir_def_as_alu_or_null(test->condition.ssa);
    if (!cmp ||
        (cmp->op != nir_op_ieq && cmp->op != nir_op_ige && cmp->op != nir_op_uge) ||
        !nir_alu_src_is_trivial_ssa(&cmp->src[0], 1) ||
        !nir_alu_src_is_trivial_ssa(&cmp->src[1], 1)) {
        return nullptr;
    }
    nir_def *idx = cmp->src[0].src.ssa;
    nir_def *bound = cmp->src[1].src.ssa;
    if (idx->bit_size != 32 || nir_def_instr(bound)->block == head || nir_src_is_const(cmp->src[1].src)) {
        return nullptr;
    }
    nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
    nir_def *initial = nullptr;
    bool post = false;
    nir_foreach_phi(p, head) {
        nir_def *step = nir_phi_get_src_from_block(p, tail)->src.ssa;
        auto *inc = nir_def_as_alu_or_null(step);
        if (!arithmetic &&
            idx == step &&
            inc &&
            inc->op == nir_op_iadd &&
            inc->src[0].src.ssa == &p->def &&
            nir_alu_src_is_trivial_ssa(&inc->src[0], 1) &&
            cmp->op != nir_op_ieq) {
            auto lane = nir_scalar_resolved(nir_phi_get_src_from_block(p, pre)->src.ssa, 0);
            auto size = nir_scalar_resolved(inc->src[1].src.ssa, inc->src[1].swizzle[0]);
            if (nir_def_is_intrinsic(lane.def) &&
                nir_scalar_intrinsic_op(lane) == nir_intrinsic_load_local_invocation_id &&
                nir_def_is_intrinsic(size.def) &&
                nir_scalar_intrinsic_op(size) == nir_intrinsic_load_workgroup_size &&
                lane.comp == size.comp &&
                nir_def_instr(size.def)->block != head) {
                // Reserve a full group for the original loop. Even the last lane's next index
                // then stays below the bound without signed or unsigned wrap.
                *stride = nir_channel(b, size.def, size.comp);
                auto *end = cmp->op == nir_op_ige ? nir_imax(b, bound, *stride) : nir_umax(b, bound, *stride);
                return nir_isub(b, end, *stride);
            }
        }
        if ((idx == &p->def || idx == step) &&
            inc &&
            inc->op == nir_op_iadd &&
            inc->src[0].src.ssa == &p->def &&
            nir_alu_src_is_trivial_ssa(&inc->src[0], 1) &&
            nir_src_is_const(inc->src[1].src) &&
            nir_alu_src_as_uint(inc->src[1]) == 1) {
            const nir_src &seed = nir_phi_get_src_from_block(p, pre)->src;
            post = idx == step;
            if (post && (!nir_src_is_const(seed) || nir_src_as_uint(seed) != 0)) {
                return nullptr;
            }
            if (!arithmetic) {
                // Leave simple forward scans alone when the induction value only feeds additions.
                bool additive = true;
                nir_foreach_use(use, &p->def) {
                    if (!nir_src_is_if(use) && nir_src_use_instr(use)->block == head) {
                        nir_instr *consumer = nir_src_use_instr(use);
                        if (consumer->type != nir_instr_type_alu || nir_instr_as_alu(consumer)->op != nir_op_iadd) {
                            additive = false;
                            break;
                        }
                    }
                }
                if (additive) {
                    return nullptr;
                }
            }
            initial = seed.ssa;
            break;
        }
    }
    if (!initial) {
        return nullptr;
    }

    nir_def *first = post ? nir_iadd_imm(b, initial, 1) : initial;
    // Count successful backedges, keeping the last iteration in the original loop even on wraparound.
    nir_def *distance = read_loop_distance(b, first, bound);
    if (cmp->op != nir_op_ieq && !entry_orders_bounds(loop, cmp->op, first, bound)) {
        nir_def *active = cmp->op == nir_op_ige ? nir_ilt(b, first, bound) : nir_ult(b, first, bound);
        distance = nir_bcsel(b, active, distance, nir_imm_int(b, 0));
    }
    return distance;
}

static bool strip_mine_loop(nir_shader *nir, nir_loop *loop) {
    bool arithmetic = false;
    unsigned width = strip_mine_width(loop, arithmetic);
    if (!width) {
        return false;
    }
    nir_builder b = nir_builder_at(nir_before_cf_node(&loop->cf_node));
    nir_def *stride = nullptr;
    nir_def *distance = loop_backedges(&b, loop, arithmetic, &stride);
    if (stride)
        width = 4;
    if (!distance) {
        return false;
    }

    nir_block *head = nir_loop_first_block(loop);
    nir_block *tail = nir_loop_last_block(loop);
    nir_block *pre = nir_cursor_current_block(b.cursor);
    struct Carry {
        nir_phi_instr *orig;
        nir_phi_instr *copy;
        nir_def *next;
        nir_def *previous = nullptr;
    };
    std::vector<Carry> carries;
    nir_foreach_phi(p, head) {
        nir_def *seed = nir_phi_get_src_from_block(p, pre)->src.ssa;
        carries.push_back({p, nullptr, seed});
    }
    nir_def *span = stride ? nir_imul_imm(&b, stride, width) : nir_imm_int(&b, width);
    auto *main_loop = nir_push_loop(&b);
    main_loop->control = nir_loop_control_dont_unroll;
    loop->control = nir_loop_control_dont_unroll;
    auto make_phi = [&](nir_def *seed) {
        auto *p = nir_phi_instr_create(nir);
        nir_def_init(&p->instr, &p->def, seed->num_components, seed->bit_size);
        nir_phi_instr_add_src(p, pre, seed);
        return p;
    };
    auto *remaining = make_phi(distance);
    for (auto &c : carries) {
        c.copy = make_phi(c.next);
        c.next = &c.copy->def;
    }
    auto *map = _mesa_pointer_hash_table_create(nullptr);
    nir_break_if(&b, nir_ult(&b, &remaining->def, span));
    auto advance = [&] {
        // Update all phi inputs together, including cross-coupled recurrences.
        for (auto &c : carries) {
            _mesa_hash_table_insert(map, &c.orig->def, c.next);
        }
        nir_foreach_instr(instr, head) {
            if (instr->type != nir_instr_type_phi) {
                nir_builder_instr_insert(&b, nir_instr_clone_deep(nir, instr, map));
            }
        }
        for (auto &c : carries) {
            nir_def *step = nir_phi_get_src_from_block(c.orig, tail)->src.ssa;
            auto *entry = _mesa_hash_table_search(map, step);
            c.next = entry ? static_cast<nir_def *>(entry->data) : step;
        }
    };
    for (unsigned i = 0; i < width; ++i) {
        advance();
    }
    nir_block *back = nir_loop_last_block(main_loop);
    nir_phi_instr_add_src(remaining, back, nir_isub(&b, &remaining->def, span));
    for (auto &c : carries) {
        nir_phi_instr_add_src(c.copy, back, c.next);
    }
    nir_pop_loop(&b, main_loop);
    b.cursor = nir_before_block(nir_loop_first_block(main_loop));
    nir_builder_instr_insert(&b, &remaining->instr);
    for (auto &c : carries) {
        nir_builder_instr_insert(&b, &c.copy->instr);
        c.next = &c.copy->def;
    }
    if (width == 4) {
        b.cursor = nir_before_cf_node(&loop->cf_node);
        auto emit_tail = [&](unsigned step, nir_def *active) {
            for (auto &c : carries) {
                c.previous = c.next;
            }
            auto *part = nir_push_if(&b, active);
            for (unsigned i = 0; i < step; ++i) {
                advance();
            }
            nir_pop_if(&b, part);
            for (auto &c : carries) {
                c.next = nir_if_phi(&b, c.next, c.previous);
            }
        };
        if (stride) {
            // The distance excludes one full group. Leave the lane-dependent exit in the original loop.
            emit_tail(2, nir_uge(&b, &remaining->def, nir_imul_imm(&b, stride, 2)));
        } else {
            // The original body consumes the final iteration, even when the trip count wraps.
            for (unsigned step = width / 2; step; step /= 2) {
                emit_tail(step, nir_ine_imm(&b, nir_iand_imm(&b, distance, step), 0));
            }
            auto *test = nir_block_get_following_if(head);
            nir_src_rewrite(&test->condition, nir_imm_true(&b));
        }
    }
    _mesa_hash_table_destroy(map, nullptr);
    nir_block *epilog = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
    for (auto &c : carries) {
        nir_src_rewrite(&nir_phi_get_src_from_block(c.orig, epilog)->src, c.next);
    }
    return true;
}

static bool pipeline_shared_reads(nir_shader *shader, nir_loop *loop) {
    auto *test = read_loop_exit(loop);
    if (!test)
        return false;
    auto *head = nir_loop_first_block(loop);
    auto *tail = nir_loop_last_block(loop);
    auto *cmp = nir_def_as_alu_or_null(test->condition.ssa);
    if (!cmp ||
        cmp->op != nir_op_ieq ||
        cmp->instr.block != head ||
        !nir_instr_is_last(&cmp->instr) ||
        !nir_alu_src_is_trivial_ssa(&cmp->src[0], 1) ||
        nir_def_instr(cmp->src[1].src.ssa)->block == head)
        return false;
    auto *next = cmp->src[0].src.ssa;
    auto *step = nir_def_as_alu_or_null(next);
    if (!step ||
        step->op != nir_op_iadd ||
        next->bit_size != 32 ||
        next->num_components != 1 ||
        nir_instr_prev(&cmp->instr) != &step->instr ||
        !nir_alu_src_is_trivial_ssa(&step->src[0], 1) ||
        !nir_src_is_const(step->src[1].src) ||
        nir_alu_src_as_uint(step->src[1]) != 1 ||
        nir_def_instr(step->src[1].src.ssa)->block == head)
        return false;
    auto *index = step->src[0].src.ssa;
    auto *def = nir_def_instr(index);
    if (def->block != head || def->type != nir_instr_type_phi)
        return false;
    auto *phi = nir_instr_as_phi(def);
    if (nir_phi_get_src_from_block(phi, tail)->src.ssa != next)
        return false;

    // The producer reads global memory, then the workgroup consumes only shared memory.
    // A device fence, another global effect or a split barrier prevents read-ahead.
    std::vector<nir_instr *> producer, shared;
    std::vector<nir_intrinsic_instr *> stores;
    unsigned barriers = 0, loads = 0;
    nir_foreach_instr(instr, head) {
        if (instr->type == nir_instr_type_phi)
            continue;
        if (instr->type == nir_instr_type_intrinsic) {
            auto *op = nir_instr_as_intrinsic(instr);
            switch (op->intrinsic) {
            case nir_intrinsic_barrier:
                if (++barriers > 2 ||
                    nir_intrinsic_execution_scope(op) != SCOPE_WORKGROUP ||
                    nir_intrinsic_memory_scope(op) != SCOPE_WORKGROUP ||
                    nir_intrinsic_memory_modes(op) != nir_var_mem_shared ||
                    (nir_intrinsic_memory_semantics(op) & NIR_MEMORY_CONTROL_ARRIVE_WAIT))
                    return false;
                continue;
            case nir_intrinsic_store_shared:
                if (barriers || nir_intrinsic_access(op) || nir_def_instr(op->src[1].ssa)->block == head)
                    return false;
                stores.push_back(op);
                continue;
            case nir_intrinsic_load_shared:
                if (barriers != 1 || nir_intrinsic_access(op))
                    return false;
                shared.push_back(instr);
                continue;
            case nir_intrinsic_load_global_nv:
                if (barriers || nir_intrinsic_access(op) || op->def.num_components != 1 || op->def.bit_size != 32)
                    return false;
                ++loads;
                break;
            case nir_intrinsic_ldc_nv:
                if (!nir_src_is_const(op->src[0]) ||
                    !nir_src_is_const(op->src[1]) ||
                    nir_intrinsic_access(op) != ACCESS_CAN_REORDER)
                    return false;
                break;
            default:
                return false;
            }
        } else if (instr->type != nir_instr_type_alu && instr->type != nir_instr_type_load_const) {
            return false;
        }
        if (!barriers)
            producer.push_back(instr);
    }
    if (barriers != 2 || loads < 2 || loads > 4 || shared.size() < 8 || loads != stores.size() || producer.size() > 160)
        return false;

    // Only the induction variable may enter from a backedge. Only tile values may escape.
    std::unordered_set<nir_instr *> local(producer.begin(), producer.end());
    for (auto *store : stores) {
        auto *load = nir_src_as_intrinsic(store->src[0]);
        if (!load || load->instr.block != head || load->intrinsic != nir_intrinsic_load_global_nv)
            return false;
        nir_foreach_use_including_if(use, &load->def) {
            if (use != &store->src[0])
                return false;
        }
        local.insert(&store->instr);
    }
    auto available = [](nir_src *src, void *data) {
        auto *iv = static_cast<nir_def *>(data);
        auto *parent = nir_def_instr(src->ssa);
        return parent->block != nir_def_instr(iv)->block || src->ssa == iv || parent->type != nir_instr_type_phi;
    };
    for (auto *instr : producer) {
        if (!nir_foreach_src(instr, available, index))
            return false;
        nir_foreach_use_including_if(use, nir_instr_def(instr)) {
            if (nir_src_is_if(use) || !local.count(nir_src_use_instr(use)))
                return false;
        }
    }

    auto *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
    auto *map = _mesa_pointer_hash_table_create(nullptr);
    _mesa_hash_table_insert(map, index, nir_phi_get_src_from_block(phi, pre)->src.ssa);
    nir_builder b = nir_builder_at(nir_before_cf_node(&loop->cf_node));
    for (auto *instr : producer)
        nir_builder_instr_insert(&b, nir_instr_clone_deep(shader, instr, map));
    b.cursor = nir_before_block(head);
    for (auto *store : stores) {
        auto *value = store->src[0].ssa;
        auto *carry = nir_phi_instr_create(shader);
        nir_def_init(&carry->instr, &carry->def, 1, 32);
        nir_phi_instr_add_src(carry, pre, static_cast<nir_def *>(_mesa_hash_table_search(map, value)->data));
        nir_phi_instr_add_src(carry, tail, value);
        nir_builder_instr_insert(&b, &carry->instr);
        nir_src_rewrite(&store->src[0], &carry->def);
    }
    _mesa_hash_table_destroy(map, nullptr);

    // Leave the last eighth of the shared reads and their math available to overlap the next tile.
    auto *anchor = shared[shared.size() - shared.size() / 8 - 1];
    nir_instr_move(nir_after_instr(anchor), &step->instr);
    nir_instr_move(nir_after_instr(&step->instr), &cmp->instr);
    b.cursor = nir_after_instr(&cmp->instr);
    // The last iteration still consumes its tile, but must issue no reads past the bound.
    auto *more = nir_inot(&b, &cmp->def);
    nir_foreach_use_safe(use, index) {
        if (local.count(nir_src_use_instr(use)))
            nir_src_rewrite(use, next);
    }
    for (auto *instr : producer) {
        if (instr->type == nir_instr_type_intrinsic) {
            auto *load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic == nir_intrinsic_load_global_nv)
                nir_src_rewrite(&load->src[2], nir_iand(&b, more, load->src[2].ssa));
        }
        nir_instr_move(b.cursor, instr);
        b.cursor = nir_after_instr(instr);
    }
    return true;
}

static bool is_masked_block(nir_if *branch) {
    return branch &&
           branch->control == nir_selection_control_none &&
           nir_cf_list_is_empty_block(&branch->else_list) &&
           exec_list_is_singular(&branch->then_list);
}

static bool is_conditional_accumulation(nir_if *branch) {
    if (!is_masked_block(branch))
        return false;

    auto *body = nir_if_first_then_block(branch);
    unsigned cost = 0;
    nir_foreach_instr(instr, body) {
        if (instr->type != nir_instr_type_alu)
            return false;
        auto *op = nir_instr_as_alu(instr);
        if (op->def.bit_size != 32 ||
            (cost += op->def.num_components) > 8 ||
            (op->op != nir_op_fadd &&
             op->op != nir_op_ffma &&
             op->op != nir_op_fmul &&
             op->op != nir_op_frsq &&
             op->op != nir_op_fsqrt &&
             op->op != nir_op_frcp))
            return false;
    }
    auto *join = nir_cf_node_as_block(nir_cf_node_next(&branch->cf_node));
    if (!nir_first_phi_in_block(join))
        return false;
    nir_foreach_phi(phi, join) {
        auto *carry = nir_phi_get_src_from_block(phi, nir_if_first_else_block(branch))->src.ssa;
        auto *sum = nir_def_as_alu_or_null(nir_phi_get_src_from_block(phi, body)->src.ssa);
        if (!nir_def_is_phi(carry) ||
            !nir_get_loop_from_first_loop_block(nir_def_instr(carry)->block) ||
            !sum ||
            sum->instr.block != body)
            return false;
        if (sum->op == nir_op_ffma && sum->src[2].src.ssa == carry)
            continue;
        if (sum->op != nir_op_fadd || (sum->src[0].src.ssa != carry && sum->src[1].src.ssa != carry))
            return false;
    }
    return true;
}

static bool predicate_guarded_read(nir_builder &b, nir_if *branch) {
    if (!is_masked_block(branch))
        return false;
    auto *test = nir_def_as_alu_or_null(branch->condition.ssa);
    if (!test ||
        test->op != nir_op_ine ||
        (!nir_def_is_phi(test->src[0].src.ssa) && !nir_def_is_phi(test->src[1].src.ssa)))
        return false;
    auto *body = nir_if_first_then_block(branch);
    auto *skip = nir_if_first_else_block(branch);
    auto *join = nir_cf_node_as_block(nir_cf_node_next(&branch->cf_node));
    if (!nir_first_phi_in_block(join))
        return false;
    nir_foreach_phi(phi, join) {
        auto *carry = nir_phi_get_src_from_block(phi, skip)->src.ssa;
        if (carry->bit_size != 32 || !nir_def_is_phi(carry) || nir_def_instr(carry)->block != test->instr.block)
            return false;
    }
    nir_intrinsic_instr *load = nullptr;
    unsigned cost = 0;
    nir_foreach_instr(instr, body) {
        if (++cost > 24)
            return false;
        if (instr->type == nir_instr_type_alu || instr->type == nir_instr_type_load_const)
            continue;
        if (load || instr->type != nir_instr_type_intrinsic)
            return false;
        load = nir_instr_as_intrinsic(instr);
        if (load->intrinsic != nir_intrinsic_load_global_constant ||
            (nir_intrinsic_access(load) &
             (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_VOLATILE | ACCESS_COHERENT)) !=
                (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER) ||
            load->def.bit_size != 32 ||
            load->def.num_components > 2 ||
            nir_intrinsic_align(load) < load->def.num_components * 4u ||
            load->src[0].ssa->bit_size != 64)
            return false;
    }
    if (!load)
        return false;

    // Predicate the read itself. The address need not be mapped for an excluded lane.
    b.cursor = nir_before_cf_node(&branch->cf_node);
    nir_foreach_instr_safe(instr, body) {
        if (instr->type == nir_instr_type_intrinsic) {
            _nir_load_global_nv_indices idx {};
            idx.access = nir_intrinsic_access(load);
            idx.align_mul = nir_intrinsic_align_mul(load);
            idx.align_offset = nir_intrinsic_align_offset(load);
            auto *value = _nir_build_load_global_nv(
                &b, load->def.num_components, 32, load->src[0].ssa, nir_imm_int64(&b, 0), branch->condition.ssa, idx);
            nir_def_replace(&load->def, value);
        } else {
            nir_instr_move(b.cursor, instr);
            b.cursor = nir_after_instr(instr);
        }
    }
    nir_foreach_phi_safe(phi, join) {
        auto *value = nir_phi_get_src_from_block(phi, body)->src.ssa;
        auto *carry = nir_phi_get_src_from_block(phi, skip)->src.ssa;
        nir_def_replace(&phi->def, nir_bcsel(&b, branch->condition.ssa, value, carry));
    }
    nir_cf_node_remove(&branch->cf_node);
    return true;
}

void nvair_opt_conditional_accumulations(nir_shader *shader) {
    auto *impl = nir_shader_get_entrypoint(shader);
    bool flatten = false;
    nir_foreach_block(block, impl) {
        auto *branch = nir_block_get_following_if(block);
        if (!is_conditional_accumulation(branch))
            continue;
        nir_metadata_require(impl, nir_metadata_divergence);
        if (nir_src_is_divergent(&branch->condition)) {
            branch->control = nir_selection_control_flatten;
            flatten = true;
        }
    }
    if (flatten) {
        // Select the previous accumulator on inactive lanes, including when the speculative result is NaN.
        nir_opt_peephole_select_options options {};
        nir_opt_peephole_select(shader, &options);
    }
    bool progress = false;
    auto b = nir_builder_create(impl);
    nir_foreach_loop(loop, impl) {
        progress |= predicate_guarded_read(b, nir_block_get_following_if(nir_loop_first_block(loop)));
    }
    nir_progress(progress, impl, nir_metadata_none);
}

static bool is_tile_mask(nir_if *branch) {
    if (!is_masked_block(branch))
        return false;
    auto *join = nir_cf_node_as_block(nir_cf_node_next(&branch->cf_node));
    if (!nir_block_get_following_if(join))
        return false;
    unsigned cost = 0;
    nir_foreach_instr(instr, nir_if_first_then_block(branch)) {
        if (instr->type != nir_instr_type_alu || ++cost > 16)
            return false;
    }
    unsigned reads = 0, stores = 0;
    nir_foreach_instr(instr, join) {
        if (instr->type != nir_instr_type_intrinsic)
            continue;
        auto *op = nir_instr_as_intrinsic(instr);
        if (op->intrinsic == nir_intrinsic_barrier)
            return cost && reads >= 2 && reads <= 4 && stores == reads;
        reads += op->intrinsic == nir_intrinsic_load_global_nv;
        stores += op->intrinsic == nir_intrinsic_store_shared;
    }
    return false;
}

void nvair_opt_pipeline_tiles(nir_shader *shader) {
    auto *impl = nir_shader_get_entrypoint(shader);
    bool flatten = false;
    nir_foreach_loop(loop, impl) {
        auto *branch = nir_block_get_following_if(nir_loop_first_block(loop));
        if (is_tile_mask(branch)) {
            branch->control = nir_selection_control_flatten;
            flatten = true;
        }
    }
    if (flatten) {
        nir_opt_peephole_select_options options {};
        nir_opt_peephole_select(shader, &options);
    }
    bool progress = false;
    nir_foreach_loop(loop, impl) { progress |= pipeline_shared_reads(shader, loop); }
    nir_progress(progress, impl, nir_metadata_none);
}

static bool predicate_zero_load(nir_builder &b, nir_if *branch, const uint32_t *cbuf_bytes) {
    auto *then_block = nir_if_first_then_block(branch);
    auto *else_block = nir_if_first_else_block(branch);
    if (then_block != nir_if_last_then_block(branch) ||
        else_block != nir_if_last_else_block(branch) ||
        nir_block_ends_in_jump(then_block) ||
        nir_block_ends_in_jump(else_block))
        return false;
    auto *join = nir_cf_node_as_block(nir_cf_node_next(&branch->cf_node));
    auto *phi = nir_first_phi_in_block(join);
    if (!phi || nir_next_phi(phi) || phi->def.num_components != 1 || phi->def.bit_size != 32)
        return false;
    const nir_src &fallback = nir_phi_get_src_from_block(phi, else_block)->src;
    if (!nir_src_is_const(fallback) || nir_src_as_uint(fallback))
        return false;
    nir_foreach_instr(ins, else_block) {
        if (ins->type != nir_instr_type_load_const)
            return false;
    }
    auto *load = nir_src_as_intrinsic(nir_phi_get_src_from_block(phi, then_block)->src);
    if (!load ||
        load->intrinsic != nir_intrinsic_load_global ||
        &load->instr != nir_block_last_instr(then_block) ||
        nir_intrinsic_access(load) ||
        nir_intrinsic_align(load) < 4u ||
        load->src[0].ssa->bit_size != 64)
        return false;
    // Only address arithmetic and fixed reads within already bound constant buffers can run on inactive lanes.
    nir_foreach_instr(ins, then_block) {
        if (ins == &load->instr || ins->type == nir_instr_type_load_const || ins->type == nir_instr_type_alu)
            continue;
        if (ins->type != nir_instr_type_intrinsic)
            return false;
        auto *ldc = nir_instr_as_intrinsic(ins);
        if (ldc->intrinsic != nir_intrinsic_ldc_nv ||
            !nir_src_is_const(ldc->src[0]) ||
            !nir_src_is_const(ldc->src[1]) ||
            nir_intrinsic_access(ldc) != ACCESS_CAN_REORDER ||
            nir_intrinsic_base(ldc) != 0u)
            return false;
        const uint64_t bank = nir_src_as_uint(ldc->src[0]);
        const uint64_t offset = nir_src_as_uint(ldc->src[1]);
        const uint32_t bytes = ldc->def.num_components * ldc->def.bit_size / 8u;
        if (bank > NV_MAX_HW_CBUFS || bytes > cbuf_bytes[bank] || offset > cbuf_bytes[bank] - bytes)
            return false;
    }
    nir_foreach_instr_safe(ins, then_block) {
        if (ins == &load->instr)
            break;
        nir_instr_move(nir_before_cf_node(&branch->cf_node), ins);
    }
    // The LDG predicate suppresses the memory access and returns all-zero bits when false.
    b.cursor = nir_before_cf_node(&branch->cf_node);
    _nir_load_global_nv_indices idx {};
    idx.align_mul = nir_intrinsic_align_mul(load);
    idx.align_offset = nir_intrinsic_align_offset(load);
    auto *val =
        _nir_build_load_global_nv(&b, 1, 32, load->src[0].ssa, nir_imm_int64(&b, 0), branch->condition.ssa, idx);
    nir_def_replace(&phi->def, val);
    nir_cf_node_remove(&branch->cf_node);
    return true;
}

static bool extract_root_buf_ldc_slot(const nir_intrinsic_instr *intr,
                                      uint32_t expected_comps,
                                      uint32_t expected_bits,
                                      uint32_t expected_rem,
                                      uint32_t *out_slot) {
    if (!intr || intr->intrinsic != nir_intrinsic_ldc_nv ||
        intr->def.num_components != expected_comps ||
        intr->def.bit_size != expected_bits ||
        !nir_src_is_const(intr->src[0]) ||
        nir_src_as_uint(intr->src[0]) != NV_ROOT_CBUF_INDEX ||
        !nir_src_is_const(intr->src[1])) {
        return false;
    }
    const uint64_t off = nir_src_as_uint(intr->src[1]) + static_cast<uint64_t>(nir_intrinsic_base(intr));
    if (off < NV_ROOT_CBUF_BUFFERS_OFFSET) {
        return false;
    }
    const uint64_t field = off - NV_ROOT_CBUF_BUFFERS_OFFSET;
    if ((field % 8u) != expected_rem || (field / 8u) >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return false;
    }
    *out_slot = static_cast<uint32_t>(field / 8u);
    return true;
}

enum class RootBufOrigin : uint8_t {
    None = 0,
    Cycle = 1,
    Single = 2,
    Ambiguous = 3,
};

struct RootBufTrace {
    RootBufOrigin kind = RootBufOrigin::None;
    uint32_t slot = 0u;
};

static RootBufTrace trace_root_buf_origin(nir_def *def,
                                          std::unordered_map<nir_def *, RootBufTrace> &memo,
                                          std::unordered_set<nir_def *> &active,
                                          int depth,
                                          bool *saw_cycle) {
    if (!def || depth > 32) {
        return {RootBufOrigin::Ambiguous, 0u};
    }
    if (auto it = memo.find(def); it != memo.end()) {
        return it->second;
    }
    if (!active.insert(def).second) {
        if (saw_cycle) {
            *saw_cycle = true;
        }
        return {RootBufOrigin::Cycle, 0u};
    }

    bool local_cycle = false;
    RootBufTrace res {RootBufOrigin::None, 0u};
    const nir_instr *instr = nir_def_instr(def);
    if (instr->type == nir_instr_type_intrinsic) {
        uint32_t slot = 0u;
        if (extract_root_buf_ldc_slot(nir_instr_as_intrinsic(instr), 1u, 64u, 0u, &slot)) {
            res = {RootBufOrigin::Single, slot};
        }
    } else if (instr->type == nir_instr_type_alu) {
        const nir_alu_instr *alu = nir_instr_as_alu(instr);
        switch (alu->op) {
        case nir_op_mov:
            res = trace_root_buf_origin(alu->src[0].src.ssa, memo, active, depth + 1, &local_cycle);
            break;
        case nir_op_pack_64_2x32: {
            nir_def *s = alu->src[0].src.ssa;
            uint32_t slot = 0u;
            if (nir_def_is_intrinsic(s) &&
                extract_root_buf_ldc_slot(nir_def_as_intrinsic(s), 2u, 32u, 0u, &slot)) {
                res = {RootBufOrigin::Single, slot};
            } else if (nir_def_instr(s)->type == nir_instr_type_alu) {
                const nir_alu_instr *va = nir_instr_as_alu(nir_def_instr(s));
                uint32_t slo = 0u;
                uint32_t shi = 0u;
                if (va->op == nir_op_vec2 &&
                    nir_def_is_intrinsic(va->src[0].src.ssa) &&
                    nir_def_is_intrinsic(va->src[1].src.ssa) &&
                    extract_root_buf_ldc_slot(nir_def_as_intrinsic(va->src[0].src.ssa), 1u, 32u, 0u, &slo) &&
                    extract_root_buf_ldc_slot(nir_def_as_intrinsic(va->src[1].src.ssa), 1u, 32u, 4u, &shi) &&
                    slo == shi) {
                    res = {RootBufOrigin::Single, slo};
                }
            }
            break;
        }
        case nir_op_pack_64_2x32_split: {
            nir_def *lo = alu->src[0].src.ssa;
            nir_def *hi = alu->src[1].src.ssa;
            auto unwrap_split_pair = [](nir_def *a, nir_def *b, nir_def **out_v, uint32_t *out_slot) -> int {
                uint32_t slo = 0u;
                uint32_t shi = 0u;
                if (nir_def_is_intrinsic(a) && nir_def_is_intrinsic(b) &&
                    extract_root_buf_ldc_slot(nir_def_as_intrinsic(a), 1u, 32u, 0u, &slo) &&
                    extract_root_buf_ldc_slot(nir_def_as_intrinsic(b), 1u, 32u, 4u, &shi) &&
                    slo == shi) {
                    *out_slot = slo;
                    return 1;
                }
                if (nir_def_instr(a)->type == nir_instr_type_alu && nir_def_instr(b)->type == nir_instr_type_alu) {
                    const nir_alu_instr *aa = nir_instr_as_alu(nir_def_instr(a));
                    const nir_alu_instr *ba = nir_instr_as_alu(nir_def_instr(b));
                    if (aa->op == nir_op_unpack_64_2x32_split_x && ba->op == nir_op_unpack_64_2x32_split_y &&
                        aa->src[0].src.ssa == ba->src[0].src.ssa && aa->src[0].src.ssa->bit_size == 64u) {
                        *out_v = aa->src[0].src.ssa;
                        return 2;
                    }
                }
                return 0;
            };
            nir_def *paired_v = nullptr;
            uint32_t paired_slot = 0u;
            const int pk = unwrap_split_pair(lo, hi, &paired_v, &paired_slot);
            if (pk == 1) {
                res = {RootBufOrigin::Single, paired_slot};
            } else if (pk == 2) {
                res = trace_root_buf_origin(paired_v, memo, active, depth + 1, &local_cycle);
            } else if (nir_def_instr(lo)->type == nir_instr_type_phi &&
                       nir_def_instr(hi)->type == nir_instr_type_phi &&
                       nir_def_instr(lo)->block == nir_def_instr(hi)->block) {
                // split_64bit_phis_to_u32 runs before this pass and turns 64-bit phis into
                // pack_64_2x32_split(phi_lo, phi_hi) with matched unpack_64_2x32_split_x/y inputs.
                nir_phi_instr *phi_lo = nir_instr_as_phi(nir_def_instr(lo));
                nir_phi_instr *phi_hi = nir_instr_as_phi(nir_def_instr(hi));
                bool saw_single = false;
                bool saw_none = false;
                uint32_t single_slot = 0u;
                bool ambiguous = false;
                unsigned cnt_lo = 0u;
                unsigned cnt_hi = 0u;
                nir_foreach_phi_src(ph, phi_hi) { (void)ph; ++cnt_hi; }
                nir_foreach_phi_src(pl, phi_lo) {
                    ++cnt_lo;
                    nir_def *hi_src = nullptr;
                    nir_foreach_phi_src(ph, phi_hi) {
                        if (ph->pred == pl->pred) {
                            hi_src = ph->src.ssa;
                            break;
                        }
                    }
                    RootBufTrace s {RootBufOrigin::None, 0u};
                    if (hi_src) {
                        nir_def *sv = nullptr;
                        uint32_t ss = 0u;
                        const int sk = unwrap_split_pair(pl->src.ssa, hi_src, &sv, &ss);
                        if (sk == 1) {
                            s = {RootBufOrigin::Single, ss};
                        } else if (sk == 2) {
                            s = trace_root_buf_origin(sv, memo, active, depth + 1, &local_cycle);
                        }
                    }
                    if (s.kind == RootBufOrigin::Cycle) {
                        continue;
                    }
                    if (s.kind == RootBufOrigin::Ambiguous) {
                        ambiguous = true;
                        break;
                    }
                    if (s.kind == RootBufOrigin::Single) {
                        if (saw_single && single_slot != s.slot) {
                            ambiguous = true;
                            break;
                        }
                        saw_single = true;
                        single_slot = s.slot;
                    } else {
                        saw_none = true;
                    }
                }
                if (!ambiguous && cnt_lo == cnt_hi) {
                    if (saw_single && saw_none) {
                        res.kind = RootBufOrigin::Ambiguous;
                    } else if (saw_single) {
                        res = {RootBufOrigin::Single, single_slot};
                    } else if (saw_none) {
                        res.kind = RootBufOrigin::None;
                    } else {
                        res.kind = RootBufOrigin::Cycle;
                    }
                } else {
                    res.kind = RootBufOrigin::Ambiguous;
                }
            }
            break;
        }
        case nir_op_iadd:
            if (alu->def.bit_size == 64u) {
                RootBufTrace a = trace_root_buf_origin(alu->src[0].src.ssa, memo, active, depth + 1, &local_cycle);
                RootBufTrace b = trace_root_buf_origin(alu->src[1].src.ssa, memo, active, depth + 1, &local_cycle);
                if (a.kind == RootBufOrigin::Ambiguous || b.kind == RootBufOrigin::Ambiguous) {
                    res.kind = RootBufOrigin::Ambiguous;
                } else if (a.kind == RootBufOrigin::Single && b.kind == RootBufOrigin::None) {
                    res = a;
                } else if (b.kind == RootBufOrigin::Single && a.kind == RootBufOrigin::None) {
                    res = b;
                } else if (a.kind == RootBufOrigin::Cycle && b.kind == RootBufOrigin::None) {
                    res.kind = RootBufOrigin::Cycle;
                } else if (b.kind == RootBufOrigin::Cycle && a.kind == RootBufOrigin::None) {
                    res.kind = RootBufOrigin::Cycle;
                } else if (a.kind != RootBufOrigin::None || b.kind != RootBufOrigin::None) {
                    res.kind = RootBufOrigin::Ambiguous;
                }
            }
            break;
        case nir_op_isub:
            if (alu->def.bit_size == 64u) {
                RootBufTrace a = trace_root_buf_origin(alu->src[0].src.ssa, memo, active, depth + 1, &local_cycle);
                RootBufTrace b = trace_root_buf_origin(alu->src[1].src.ssa, memo, active, depth + 1, &local_cycle);
                if (a.kind == RootBufOrigin::Ambiguous || b.kind == RootBufOrigin::Ambiguous) {
                    res.kind = RootBufOrigin::Ambiguous;
                } else if (b.kind == RootBufOrigin::None) {
                    res = a;
                } else {
                    res.kind = RootBufOrigin::Ambiguous;
                }
            }
            break;
        case nir_op_bcsel:
            if (alu->def.bit_size == 64u) {
                RootBufTrace t = trace_root_buf_origin(alu->src[1].src.ssa, memo, active, depth + 1, &local_cycle);
                RootBufTrace f = trace_root_buf_origin(alu->src[2].src.ssa, memo, active, depth + 1, &local_cycle);
                if (t.kind == RootBufOrigin::Single && f.kind == RootBufOrigin::Single && t.slot == f.slot) {
                    res = t;
                } else if (t.kind == RootBufOrigin::Single && f.kind == RootBufOrigin::Cycle) {
                    res = t;
                } else if (f.kind == RootBufOrigin::Single && t.kind == RootBufOrigin::Cycle) {
                    res = f;
                } else if (t.kind == RootBufOrigin::Cycle && f.kind == RootBufOrigin::Cycle) {
                    res.kind = RootBufOrigin::Cycle;
                } else if (t.kind == RootBufOrigin::None && f.kind == RootBufOrigin::None) {
                    res.kind = RootBufOrigin::None;
                } else {
                    res.kind = RootBufOrigin::Ambiguous;
                }
            }
            break;
        default:
            break;
        }
    } else if (instr->type == nir_instr_type_phi) {
        const nir_phi_instr *phi = nir_instr_as_phi(instr);
        bool saw_single = false;
        bool saw_none = false;
        uint32_t single_slot = 0u;
        bool ambiguous = false;
        nir_foreach_phi_src(ps, const_cast<nir_phi_instr *>(phi)) {
            RootBufTrace s = trace_root_buf_origin(ps->src.ssa, memo, active, depth + 1, &local_cycle);
            if (s.kind == RootBufOrigin::Cycle) {
                continue;
            }
            if (s.kind == RootBufOrigin::Ambiguous) {
                ambiguous = true;
                break;
            }
            if (s.kind == RootBufOrigin::Single) {
                if (saw_single && single_slot != s.slot) {
                    ambiguous = true;
                    break;
                }
                saw_single = true;
                single_slot = s.slot;
            } else {
                saw_none = true;
            }
        }
        if (ambiguous || (saw_single && saw_none)) {
            res.kind = RootBufOrigin::Ambiguous;
        } else if (saw_single) {
            res = {RootBufOrigin::Single, single_slot};
        } else if (saw_none) {
            res.kind = RootBufOrigin::None;
        } else {
            res.kind = RootBufOrigin::Cycle;
        }
    }

    active.erase(def);
    if (local_cycle && saw_cycle) {
        *saw_cycle = true;
    }
    if (!local_cycle && res.kind != RootBufOrigin::Cycle) {
        memo.emplace(def, res);
    }
    return res;
}

// Fragment helper lanes execute global loads when gr_gpcs_tpcs_sm_disp_ctrl bit 3 is clear
// (required for derivatives/R2UR, matching NVK). Metal shaders such as QuartzCore's
// buffer_image_blit_frag_lpf can compute negative edge offsets on helper pixels (e.g. floor(uv) = -1),
// faulting on the unmapped page before the buffer unless guarded by a predicated LDG (SM73+).
static bool extract_root_cbuf_field64(const nir_intrinsic_instr *intr,
                                      uint32_t expected_comps,
                                      uint32_t expected_bits,
                                      uint32_t base_off,
                                      uint32_t expected_rem) {
    if (!intr || intr->intrinsic != nir_intrinsic_ldc_nv ||
        intr->def.num_components != expected_comps ||
        intr->def.bit_size != expected_bits ||
        !nir_src_is_const(intr->src[0]) ||
        nir_src_as_uint(intr->src[0]) != NV_ROOT_CBUF_INDEX ||
        !nir_src_is_const(intr->src[1])) {
        return false;
    }
    const uint64_t off = nir_src_as_uint(intr->src[1]) + static_cast<uint64_t>(nir_intrinsic_base(intr));
    return off == static_cast<uint64_t>(base_off) + expected_rem;
}

static nir_def *strip_scalar_movs(nir_def *def) {
    for (int d = 0; d < 8 && def; ++d) {
        nir_instr *in = nir_def_instr(def);
        if (!in || in->type != nir_instr_type_alu) {
            break;
        }
        nir_alu_instr *alu = nir_instr_as_alu(in);
        if (alu->op != nir_op_mov || alu->def.num_components != 1u ||
            alu->src[0].src.ssa->num_components != 1u || alu->src[0].swizzle[0] != 0u) {
            break;
        }
        def = alu->src[0].src.ssa;
    }
    return def;
}

static bool extract_direct_root_buf_slot(nir_def *def, uint32_t *out_slot) {
    def = strip_scalar_movs(def);
    if (!def || def->bit_size != 64u || def->num_components != 1u) {
        return false;
    }
    const nir_instr *in = nir_def_instr(def);
    if (in->type == nir_instr_type_intrinsic) {
        return extract_root_buf_ldc_slot(nir_instr_as_intrinsic(in), 1u, 64u, 0u, out_slot);
    }
    if (in->type != nir_instr_type_alu) {
        return false;
    }
    const nir_alu_instr *alu = nir_instr_as_alu(in);
    if (alu->op == nir_op_pack_64_2x32) {
        nir_def *s = alu->src[0].src.ssa;
        if (nir_def_is_intrinsic(s) && extract_root_buf_ldc_slot(nir_def_as_intrinsic(s), 2u, 32u, 0u, out_slot)) {
            return true;
        }
        if (nir_def_instr(s)->type == nir_instr_type_alu) {
            const nir_alu_instr *va = nir_instr_as_alu(nir_def_instr(s));
            uint32_t slo = 0u, shi = 0u;
            if (va->op == nir_op_vec2 &&
                nir_def_is_intrinsic(va->src[0].src.ssa) && nir_def_is_intrinsic(va->src[1].src.ssa) &&
                extract_root_buf_ldc_slot(nir_def_as_intrinsic(va->src[0].src.ssa), 1u, 32u, 0u, &slo) &&
                extract_root_buf_ldc_slot(nir_def_as_intrinsic(va->src[1].src.ssa), 1u, 32u, 4u, &shi) &&
                slo == shi) {
                *out_slot = slo;
                return true;
            }
        }
    } else if (alu->op == nir_op_pack_64_2x32_split) {
        uint32_t slo = 0u, shi = 0u;
        nir_def *lo = strip_scalar_movs(alu->src[0].src.ssa);
        nir_def *hi = strip_scalar_movs(alu->src[1].src.ssa);
        if (lo && hi && nir_def_is_intrinsic(lo) && nir_def_is_intrinsic(hi) &&
            extract_root_buf_ldc_slot(nir_def_as_intrinsic(lo), 1u, 32u, 0u, &slo) &&
            extract_root_buf_ldc_slot(nir_def_as_intrinsic(hi), 1u, 32u, 4u, &shi) &&
            slo == shi) {
            *out_slot = slo;
            return true;
        }
    }
    return false;
}

static bool is_direct_rodata_base(nir_def *def) {
    def = strip_scalar_movs(def);
    if (!def || def->bit_size != 64u || def->num_components != 1u) {
        return false;
    }
    const nir_instr *in = nir_def_instr(def);
    if (in->type == nir_instr_type_intrinsic) {
        return extract_root_cbuf_field64(nir_instr_as_intrinsic(in), 1u, 64u, NV_ROOT_CBUF_RODATA_VA_OFFSET, 0u);
    }
    if (in->type == nir_instr_type_alu) {
        const nir_alu_instr *alu = nir_instr_as_alu(in);
        if (alu->op == nir_op_pack_64_2x32 && nir_def_is_intrinsic(alu->src[0].src.ssa)) {
            return extract_root_cbuf_field64(
                nir_def_as_intrinsic(alu->src[0].src.ssa), 2u, 32u, NV_ROOT_CBUF_RODATA_VA_OFFSET, 0u);
        }
        if (alu->op == nir_op_pack_64_2x32_split) {
            nir_def *lo = strip_scalar_movs(alu->src[0].src.ssa);
            nir_def *hi = strip_scalar_movs(alu->src[1].src.ssa);
            return lo && hi && nir_def_is_intrinsic(lo) && nir_def_is_intrinsic(hi) &&
                   extract_root_cbuf_field64(nir_def_as_intrinsic(lo), 1u, 32u, NV_ROOT_CBUF_RODATA_VA_OFFSET, 0u) &&
                   extract_root_cbuf_field64(nir_def_as_intrinsic(hi), 1u, 32u, NV_ROOT_CBUF_RODATA_VA_OFFSET, 4u);
        }
    }
    return false;
}

static bool is_clamped_rodata_addr(nir_def *def, uint32_t *out_max_u32_off) {
    def = strip_scalar_movs(def);
    if (!def || def->bit_size != 64u || def->num_components != 1u) {
        return false;
    }
    if (is_direct_rodata_base(def)) {
        *out_max_u32_off = 0u;
        return true;
    }
    if (!nir_def_is_alu(def)) {
        return false;
    }
    const nir_alu_instr *alu = nir_def_as_alu(def);
    if (alu->op != nir_op_iadd) {
        return false;
    }
    for (int side = 0; side < 2; ++side) {
        if (!is_direct_rodata_base(alu->src[side].src.ssa)) {
            continue;
        }
        nir_def *off = strip_scalar_movs(alu->src[1 - side].src.ssa);
        if (!off || !nir_def_is_alu(off)) {
            continue;
        }
        const nir_alu_instr *oalu = nir_def_as_alu(off);
        if (oalu->op != nir_op_u2u64) {
            continue;
        }
        nir_def *u = strip_scalar_movs(oalu->src[0].src.ssa);
        if (!u || u->bit_size != 32u || !nir_def_is_alu(u)) {
            continue;
        }
        const nir_alu_instr *ualu = nir_def_as_alu(u);
        if (ualu->op == nir_op_umin) {
            if (nir_src_is_const(ualu->src[1].src)) {
                *out_max_u32_off = static_cast<uint32_t>(nir_src_as_uint(ualu->src[1].src));
                return true;
            }
            if (nir_src_is_const(ualu->src[0].src)) {
                *out_max_u32_off = static_cast<uint32_t>(nir_src_as_uint(ualu->src[0].src));
                return true;
            }
        }
    }
    return false;
}

static bool extract_u32_scaled_offset(nir_def *canon_base, uint32_t slot, nir_def **out_idx32, uint32_t *out_stride) {
    canon_base = strip_scalar_movs(canon_base);
    if (!canon_base || canon_base->bit_size != 64u || canon_base->num_components != 1u) {
        return false;
    }
    nir_instr *in = nir_def_instr(canon_base);
    if (!in || in->type != nir_instr_type_alu) {
        return false;
    }
    nir_alu_instr *add = nir_instr_as_alu(in);
    if (add->op != nir_op_iadd) {
        return false;
    }
    nir_def *off = nullptr;
    for (int side = 0; side < 2; ++side) {
        uint32_t s = 0u;
        if (extract_direct_root_buf_slot(add->src[side].src.ssa, &s) && s == slot) {
            off = strip_scalar_movs(add->src[1 - side].src.ssa);
            break;
        }
    }
    if (!off || off->bit_size != 64u || off->num_components != 1u) {
        return false;
    }
    auto unwrap_u32 = [](nir_def *v) -> nir_def * {
        v = strip_scalar_movs(v);
        if (!v || v->bit_size != 64u || v->num_components != 1u) {
            return nullptr;
        }
        nir_instr *vi = nir_def_instr(v);
        if (!vi || vi->type != nir_instr_type_alu) {
            return nullptr;
        }
        nir_alu_instr *va = nir_instr_as_alu(vi);
        if (va->op == nir_op_u2u64 && va->src[0].src.ssa->bit_size == 32u &&
            va->src[0].src.ssa->num_components == 1u && va->src[0].swizzle[0] == 0u) {
            return va->src[0].src.ssa;
        }
        if (va->op == nir_op_pack_64_2x32_split && nir_src_is_const(va->src[1].src) &&
            nir_src_comp_as_uint(va->src[1].src, va->src[1].swizzle[0]) == 0u &&
            va->src[0].src.ssa->bit_size == 32u && va->src[0].src.ssa->num_components == 1u &&
            va->src[0].swizzle[0] == 0u) {
            return va->src[0].src.ssa;
        }
        return nullptr;
    };
    if (nir_def *x = unwrap_u32(off)) {
        *out_idx32 = x;
        *out_stride = 1u;
        return true;
    }
    nir_instr *oi = nir_def_instr(off);
    if (!oi || oi->type != nir_instr_type_alu) {
        return false;
    }
    nir_alu_instr *oa = nir_instr_as_alu(oi);
    if (oa->op == nir_op_ishl && nir_src_is_const(oa->src[1].src)) {
        const uint64_t sh = nir_src_comp_as_uint(oa->src[1].src, oa->src[1].swizzle[0]);
        if (sh >= 1u && sh <= 30u) {
            if (nir_def *x = unwrap_u32(oa->src[0].src.ssa)) {
                *out_idx32 = x;
                *out_stride = 1u << sh;
                return true;
            }
        }
    } else if (oa->op == nir_op_imul || oa->op == nir_op_umul_2x32_64) {
        for (int side = 0; side < 2; ++side) {
            if (!nir_src_is_const(oa->src[side].src)) {
                continue;
            }
            const uint64_t c = nir_src_comp_as_uint(oa->src[side].src, oa->src[side].swizzle[0]);
            if (c < 1u || c > UINT32_MAX) {
                continue;
            }
            nir_def *other = oa->src[1 - side].src.ssa;
            nir_def *x = (oa->op == nir_op_umul_2x32_64 && other->bit_size == 32u &&
                          other->num_components == 1u && oa->src[1 - side].swizzle[0] == 0u)
                             ? other
                             : unwrap_u32(other);
            if (x) {
                *out_idx32 = x;
                *out_stride = static_cast<uint32_t>(c);
                return true;
            }
        }
    }
    return false;
}

bool nvair_opt_bounds_check_frag_global_loads(nir_shader *nir, size_t rodata_size) {
    if (!nir || nir->info.stage != MESA_SHADER_FRAGMENT) {
        return false;
    }
    std::unordered_map<nir_def *, RootBufTrace> memo;
    std::unordered_set<nir_def *> active;
    bool progress = false;

    auto decompose_const_offset = [](nir_def *addr, int32_t base_imm, int64_t &out_off) -> nir_def * {
        int64_t acc = static_cast<int64_t>(base_imm);
        nir_def *cur = addr;
        for (int depth = 0; depth < 8 && cur; ++depth) {
            nir_instr *parent = nir_def_instr(cur);
            if (!parent || parent->type != nir_instr_type_alu) {
                break;
            }
            nir_alu_instr *alu = nir_instr_as_alu(parent);
            if (alu->op != nir_op_iadd || cur->bit_size != 64u || cur->num_components != 1u) {
                break;
            }
            if (nir_src_is_const(alu->src[1].src) && alu->src[0].src.ssa->num_components == 1u &&
                alu->src[0].swizzle[0] == 0u) {
                acc = static_cast<int64_t>(static_cast<uint64_t>(acc) +
                                           static_cast<uint64_t>(nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0])));
                cur = alu->src[0].src.ssa;
            } else if (nir_src_is_const(alu->src[0].src) && alu->src[1].src.ssa->num_components == 1u &&
                       alu->src[1].swizzle[0] == 0u) {
                acc = static_cast<int64_t>(static_cast<uint64_t>(acc) +
                                           static_cast<uint64_t>(nir_src_comp_as_uint(alu->src[0].src, alu->src[0].swizzle[0])));
                cur = alu->src[1].src.ssa;
            } else {
                break;
            }
        }
        out_off = acc;
        return cur;
    };

    struct SlotInfo {
        nir_def *buf_base = nullptr;
        nir_def *size32 = nullptr;
        nir_def *size64 = nullptr;
    };
    struct PredKey {
        uint8_t is_root;
        uint32_t slot;
        nir_def *base;
        int64_t const_off;
        uint32_t access_bytes;
        bool operator==(const PredKey &o) const {
            return is_root == o.is_root && slot == o.slot && base == o.base &&
                   const_off == o.const_off && access_bytes == o.access_bytes;
        }
    };
    struct PredKeyHash {
        size_t operator()(const PredKey &k) const {
            size_t h = std::hash<const void *> {}(k.base);
            h ^= std::hash<int64_t> {}(k.const_off) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= std::hash<uint64_t> {}((static_cast<uint64_t>(k.is_root) << 40) |
                                        (static_cast<uint64_t>(k.slot) << 16) | k.access_bytes) +
                 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct LimitKey {
        uint32_t slot;
        uint32_t access_bytes;
        bool operator==(const LimitKey &o) const { return slot == o.slot && access_bytes == o.access_bytes; }
    };
    struct LimitKeyHash {
        size_t operator()(const LimitKey &k) const {
            return std::hash<uint64_t> {}((static_cast<uint64_t>(k.slot) << 32) | k.access_bytes);
        }
    };
    struct BaseOffKey {
        uint32_t slot;
        nir_def *base;
        bool operator==(const BaseOffKey &o) const { return slot == o.slot && base == o.base; }
    };
    struct BaseOffKeyHash {
        size_t operator()(const BaseOffKey &k) const {
            size_t h = std::hash<const void *> {}(k.base);
            return h ^ (std::hash<uint32_t> {}(k.slot) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
        }
    };

    struct IdxBoundKey {
        uint32_t slot;
        uint32_t total_end;
        uint32_t stride;
        bool operator==(const IdxBoundKey &o) const {
            return slot == o.slot && total_end == o.total_end && stride == o.stride;
        }
    };
    struct IdxBoundKeyHash {
        size_t operator()(const IdxBoundKey &k) const {
            size_t h = std::hash<uint64_t> {}((static_cast<uint64_t>(k.slot) << 32) | k.total_end);
            return h ^ (std::hash<uint32_t> {}(k.stride) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
        }
    };

    nir_foreach_function_impl(impl, nir) {
        nir_metadata_require(impl, nir_metadata_dominance);
        nir_builder b = nir_builder_create(impl);
        nir_builder entry_b = nir_builder_at(nir_before_impl(impl));
        std::unordered_map<uint32_t, SlotInfo> slot_cache;
        std::unordered_map<LimitKey, nir_def *, LimitKeyHash> bound32_cache;
        std::unordered_map<LimitKey, nir_def *, LimitKeyHash> bound64_cache;
        std::unordered_map<LimitKey, nir_def *, LimitKeyHash> const_ok_cache;
        struct StrideDivInfo {
            nir_def *q0 = nullptr;
            nir_def *q1 = nullptr;
            nir_def *r0 = nullptr;
        };
        std::unordered_map<LimitKey, StrideDivInfo, LimitKeyHash> stride_div_cache;
        std::unordered_map<IdxBoundKey, nir_def *, IdxBoundKeyHash> idx_bound_cache;
        std::unordered_map<PredKey, nir_def *, PredKeyHash> dom_preds;
        std::unordered_map<BaseOffKey, nir_def *, BaseOffKeyHash> dom_base_offs;
        bool impl_progress = false;

        auto get_slot_info = [&](uint32_t slot) -> SlotInfo {
            auto it = slot_cache.find(slot);
            if (it != slot_cache.end()) {
                return it->second;
            }
            _nir_ldc_nv_indices base_idx {};
            base_idx.align_mul = 8u;
            base_idx.access = ACCESS_CAN_REORDER;
            nir_def *buf_base = _nir_build_ldc_nv(
                &entry_b, 1u, 64u,
                nir_imm_int(&entry_b, NV_ROOT_CBUF_INDEX),
                nir_imm_int(&entry_b, static_cast<int>(NV_ROOT_CBUF_BUFFERS_OFFSET + slot * 8u)),
                base_idx);

            _nir_ldc_nv_indices size_idx {};
            size_idx.align_mul = 4u;
            size_idx.access = ACCESS_CAN_REORDER;
            nir_def *buf_size32 = _nir_build_ldc_nv(
                &entry_b, 1u, 32u,
                nir_imm_int(&entry_b, NV_ROOT_CBUF_INDEX),
                nir_imm_int(&entry_b, static_cast<int>(NV_ROOT_CBUF_BUFFER_SIZES_OFFSET + slot * 4u)),
                size_idx);

            SlotInfo info {buf_base, buf_size32, nir_u2u64(&entry_b, buf_size32)};
            slot_cache.emplace(slot, info);
            return info;
        };

        auto get_bound32 = [&](uint32_t slot, uint32_t total_end, const SlotInfo &si) -> nir_def * {
            const LimitKey lk {slot, total_end};
            if (auto it = bound32_cache.find(lk); it != bound32_cache.end()) {
                return it->second;
            }
            // Exact for all u32 size32, off32 and total_end >= 1: off32 < usub_sat(size32, total_end - 1)
            // iff off32 + total_end <= size32 (without wraparound).
            nir_def *bd = (total_end <= 1u)
                              ? si.size32
                              : nir_usub_sat(&entry_b, si.size32, nir_imm_int(&entry_b, static_cast<int>(total_end - 1u)));
            bound32_cache.emplace(lk, bd);
            return bd;
        };

        auto get_bound64 = [&](uint32_t slot, uint32_t access_bytes, const SlotInfo &si) -> nir_def * {
            const LimitKey lk {slot, access_bytes};
            if (auto it = bound64_cache.find(lk); it != bound64_cache.end()) {
                return it->second;
            }
            nir_def *bd = (access_bytes <= 1u) ? si.size64 : nir_u2u64(&entry_b, get_bound32(slot, access_bytes, si));
            bound64_cache.emplace(lk, bd);
            return bd;
        };

        auto get_const_ok = [&](uint32_t slot, uint32_t total_end, const SlotInfo &si) -> nir_def * {
            const LimitKey lk {slot, total_end};
            if (auto it = const_ok_cache.find(lk); it != const_ok_cache.end()) {
                return it->second;
            }
            nir_def *ok = nir_uge_imm(&entry_b, si.size32, total_end);
            const_ok_cache.emplace(lk, ok);
            return ok;
        };

        auto get_stride_div = [&](uint32_t slot, uint32_t stride, const SlotInfo &si) -> StrideDivInfo {
            const LimitKey sk {slot, stride};
            if (auto it = stride_div_cache.find(sk); it != stride_div_cache.end()) {
                return it->second;
            }
            const bool is_pow2 = (stride & (stride - 1u)) == 0u;
            nir_def *q0 = is_pow2 ? nir_ushr_imm(&entry_b, si.size32, static_cast<unsigned>(__builtin_ctz(stride)))
                                  : nir_udiv_imm(&entry_b, si.size32, stride);
            nir_def *r0 = is_pow2 ? nir_iand_imm(&entry_b, si.size32, static_cast<int64_t>(stride - 1u))
                                  : nir_isub(&entry_b, si.size32, nir_imul_imm(&entry_b, q0, stride));
            // Caller guarantees stride >= 2, so q0 <= 0x7fffffff and q0 + 1 never overflows u32.
            StrideDivInfo info {q0, nir_iadd_imm(&entry_b, q0, 1), r0};
            stride_div_cache.emplace(sk, info);
            return info;
        };

        auto get_idx_bound = [&](uint32_t slot, uint32_t total_end, uint32_t stride, const SlotInfo &si) -> nir_def * {
            if (stride <= 1u) {
                return get_bound32(slot, total_end, si);
            }
            const IdxBoundKey ik {slot, total_end, stride};
            if (auto it = idx_bound_cache.find(ik); it != idx_bound_cache.end()) {
                return it->second;
            }
            // Share one divmod(size32, stride) across all fields of the same struct array:
            // size32 = q0*stride + r0 (0 <= r0 < stride), total_end = k*stride + rem (1 <= rem <= stride).
            // idx*stride + total_end <= size32  iff  idx < usub_sat(q0 + (r0 >= rem ? 1 : 0), k).
            const StrideDivInfo sd = get_stride_div(slot, stride, si);
            const uint32_t k = (total_end - 1u) / stride;
            const uint32_t rem = total_end - k * stride;
            nir_def *num = (rem == stride)
                               ? sd.q0
                               : nir_bcsel(&entry_b, nir_uge_imm(&entry_b, sd.r0, rem), sd.q1, sd.q0);
            nir_def *ib = (k == 0u) ? num : nir_usub_sat(&entry_b, num, nir_imm_int(&entry_b, static_cast<int>(k)));
            idx_bound_cache.emplace(ik, ib);
            return ib;
        };

        std::function<void(nir_block *)> visit_block = [&](nir_block *block) {
            std::vector<PredKey> added_preds;
            std::vector<BaseOffKey> added_base_offs;
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) {
                    continue;
                }
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                const bool is_nv = (intr->intrinsic == nir_intrinsic_load_global_nv);
                if (intr->intrinsic != nir_intrinsic_load_global &&
                    intr->intrinsic != nir_intrinsic_load_global_constant &&
                    !is_nv) {
                    continue;
                }
                const unsigned comps = intr->def.num_components;
                const unsigned bits = intr->def.bit_size;
                if (bits < 8u || (bits % 8u) != 0u || comps == 0u) {
                    continue;
                }
                const uint32_t access_bytes = (bits / 8u) * comps;
                nir_def *addr = intr->src[0].ssa;
                if (!addr || addr->bit_size != 64u) {
                    continue;
                }

                const int32_t base_imm = nir_intrinsic_has_base(intr) ? nir_intrinsic_base(intr) : 0;
                active.clear();
                bool saw_cycle = false;
                RootBufTrace origin = trace_root_buf_origin(addr, memo, active, 0, &saw_cycle);

                b.cursor = nir_before_instr(instr);
                bool has_uaddr = false;
                nir_def *uaddr = nullptr;
                if (is_nv) {
                    uaddr = intr->src[1].ssa;
                    if (uaddr && (!nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]) != 0u)) {
                        has_uaddr = true;
                        origin = {RootBufOrigin::None, 0u};
                    }
                }

                int64_t const_off = 0;
                nir_def *canon_base = has_uaddr ? nullptr : decompose_const_offset(addr, base_imm, const_off);
                uint32_t ro_max_off = 0u;
                if (!has_uaddr && rodata_size > 0u && is_clamped_rodata_addr(canon_base, &ro_max_off) &&
                    const_off >= 0 &&
                    static_cast<uint64_t>(const_off) <= rodata_size &&
                    static_cast<uint64_t>(ro_max_off) <= rodata_size - static_cast<uint64_t>(const_off) &&
                    access_bytes <= rodata_size - static_cast<uint64_t>(const_off) - static_cast<uint64_t>(ro_max_off)) {
                    // Compiler-emitted rodata load at a statically verified or umin-clamped in-range offset.
                    continue;
                }
                nir_def *in_bounds = nullptr;
                const PredKey pkey {static_cast<uint8_t>(origin.kind == RootBufOrigin::Single ? 1u : 0u),
                                    origin.kind == RootBufOrigin::Single ? origin.slot : 0u,
                                    canon_base,
                                    const_off,
                                    access_bytes};
                if (!has_uaddr) {
                    auto pit = dom_preds.find(pkey);
                    if (pit != dom_preds.end()) {
                        in_bounds = pit->second;
                    }
                }

                if (!in_bounds) {
                    if (origin.kind == RootBufOrigin::Single) {
                        const SlotInfo si = get_slot_info(origin.slot);
                        uint32_t direct_slot = 0u;
                        nir_def *idx32 = nullptr;
                        uint32_t stride = 0u;
                        const bool nonneg_u32_end =
                            !has_uaddr && const_off >= 0 &&
                            static_cast<uint64_t>(const_off) <= static_cast<uint64_t>(UINT32_MAX) - access_bytes;
                        if (!has_uaddr && extract_direct_root_buf_slot(canon_base, &direct_slot) &&
                            direct_slot == origin.slot) {
                            in_bounds = nonneg_u32_end
                                            ? get_const_ok(origin.slot,
                                                           static_cast<uint32_t>(static_cast<uint64_t>(const_off) + access_bytes),
                                                           si)
                                            : nir_imm_false(&entry_b);
                        } else if (nonneg_u32_end &&
                                   extract_u32_scaled_offset(canon_base, origin.slot, &idx32, &stride)) {
                            const uint32_t total_end =
                                static_cast<uint32_t>(static_cast<uint64_t>(const_off) + access_bytes);
                            nir_def *ib = get_idx_bound(origin.slot, total_end, stride, si);
                            in_bounds = nir_ult(&b, idx32, ib);
                        } else {
                            const BaseOffKey bok {origin.slot, canon_base};
                            nir_def *base_off64 = nullptr;
                            auto bit = dom_base_offs.find(bok);
                            if (bit != dom_base_offs.end()) {
                                base_off64 = bit->second;
                            } else {
                                base_off64 = nir_isub(&b, canon_base, si.buf_base);
                                dom_base_offs.emplace(bok, base_off64);
                                added_base_offs.push_back(bok);
                            }
                            nir_def *off64 = (const_off != 0) ? nir_iadd_imm(&b, base_off64, const_off) : base_off64;
                            in_bounds = nir_ult(&b, off64, get_bound64(origin.slot, access_bytes, si));
                        }
                    } else {
                        // Non-root pointers (e.g. argument buffers or device pointers loaded from memory):
                        // reject null/low-page and negative sign-extended offsets off null while preserving
                        // the full user GPUVA range across Turing/Ampere/Ada/Blackwell.
                        nir_def *eff_addr = base_imm ? nir_iadd_imm(&b, addr, base_imm) : addr;
                        if (has_uaddr) {
                            eff_addr = nir_iadd(&b, eff_addr, nir_u2u64(&b, uaddr));
                        }
                        in_bounds = nir_iand(&b,
                                             nir_uge_imm(&b, eff_addr, 0x10000ull),
                                             nir_ult_imm(&b, eff_addr, 0xffff000000000000ull));
                    }
                    if (!has_uaddr) {
                        dom_preds.emplace(pkey, in_bounds);
                        added_preds.push_back(pkey);
                    }
                }

                if (is_nv) {
                    nir_def *combined = nir_iand(&b, intr->src[2].ssa, in_bounds);
                    nir_src_rewrite(&intr->src[2], combined);
                } else {
                    _nir_load_global_nv_indices idx {};
                    if (nir_intrinsic_has_access(intr)) {
                        idx.access = nir_intrinsic_access(intr);
                    }
                    if (intr->intrinsic == nir_intrinsic_load_global_constant) {
                        idx.access = static_cast<gl_access_qualifier>(idx.access | ACCESS_CAN_REORDER);
                    }
                    idx.align_mul = nir_intrinsic_has_align_mul(intr) ? nir_intrinsic_align_mul(intr) : 1u;
                    idx.align_offset = nir_intrinsic_has_align_offset(intr) ? nir_intrinsic_align_offset(intr) : 0u;
                    if (idx.align_mul == 0u) {
                        idx.align_mul = 1u;
                    }
                    idx.base = base_imm;
                    nir_def *val = _nir_build_load_global_nv(
                        &b, comps, bits, addr, nir_imm_int64(&b, 0), in_bounds, idx);
                    nir_def_replace(&intr->def, val);
                }
                impl_progress = true;
            }
            for (unsigned ci = 0u; ci < block->num_dom_children; ++ci) {
                visit_block(block->dom_children[ci]);
            }
            for (const auto &k : added_preds) {
                dom_preds.erase(k);
            }
            for (const auto &k : added_base_offs) {
                dom_base_offs.erase(k);
            }
        };
        visit_block(nir_start_block(impl));
        progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
    }
    return progress;
}

void nvair_opt_predicate_zero_loads(nir_shader *shader, const NVAirReflection &refl, const FixedCbufReads &reads) {
    uint32_t cbuf_bytes[NV_MAX_HW_CBUFS + 1u] {NV_ROOT_CBUF_TOTAL_SIZE};
    for (uint32_t i = 0; i < refl.num_hw_cbufs && i < NV_MAX_HW_CBUFS; ++i)
        cbuf_bytes[i + 1u] = refl.hw_cbuf_max_bytes[i];
    for (uint32_t i = 0; i < NV_ROOT_CBUF_MAX_BUFFERS; ++i) {
        if (reads.bank[i] && reads.bank[i] <= NV_MAX_HW_CBUFS)
            cbuf_bytes[reads.bank[i]] = reads.span[i];
    }

    auto *impl = nir_shader_get_entrypoint(shader);
    nir_builder b = nir_builder_create(impl);
    bool progress = false;
    nir_foreach_block(block, impl) {
        while (auto *branch = nir_block_get_following_if(block)) {
            if (!predicate_zero_load(b, branch, cbuf_bytes))
                break;
            progress = true;
        }
    }
    nir_progress(progress, impl, nir_metadata_none);
}

void nvair_opt_strip_mine_loops(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    bool progress = false;
    nir_foreach_loop(loop, impl) { progress |= strip_mine_loop(nir, loop); }
    if (nir_progress(progress, impl, nir_metadata_none)) {
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
}

void nvair_mark_dont_unroll_barrier_loops(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return;
    }
    struct LoopStats {
        uint32_t instr_count = 0u;
        uint32_t exec_barriers = 0u;
        uint32_t sfu_count = 0u;
        bool has_nested_loop = false;
    };
    const bool is_frag = (nir->info.stage == MESA_SHADER_FRAGMENT);
    std::function<void(const struct exec_list *, LoopStats *)> scan = [&](const struct exec_list *cf_list,
                                                                          LoopStats *out) {
        foreach_list_typed(nir_cf_node, node, node, cf_list) {
            if (node->type == nir_cf_node_block) {
                nir_block *blk = nir_cf_node_as_block(node);
                nir_foreach_instr(instr, blk) {
                    if (instr->type == nir_instr_type_phi ||
                        instr->type == nir_instr_type_load_const ||
                        instr->type == nir_instr_type_undef) {
                        continue;
                    }
                    out->instr_count++;
                    if (instr->type == nir_instr_type_alu) {
                        switch (nir_instr_as_alu(instr)->op) {
                        case nir_op_frcp:
                        case nir_op_frsq:
                        case nir_op_fsqrt:
                        case nir_op_fexp2:
                        case nir_op_flog2:
                        case nir_op_fsin:
                        case nir_op_fcos:
                        case nir_op_fdiv:
                        case nir_op_fpow:
                            out->sfu_count++;
                            break;
                        default:
                            break;
                        }
                    } else if (instr->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                        if (intrin->intrinsic == nir_intrinsic_barrier &&
                            nir_intrinsic_execution_scope(intrin) != SCOPE_NONE) {
                            out->exec_barriers++;
                        }
                    }
                }
            } else if (node->type == nir_cf_node_if) {
                nir_if *nif = nir_cf_node_as_if(node);
                scan(&nif->then_list, out);
                scan(&nif->else_list, out);
            } else if (node->type == nir_cf_node_loop) {
                nir_loop *loop = nir_cf_node_as_loop(node);
                LoopStats inner;
                scan(&loop->body, &inner);
                if (inner.exec_barriers > 0u &&
                    (inner.instr_count >= 16u || inner.exec_barriers >= 2u || inner.has_nested_loop)) {
                    loop->control = nir_loop_control_dont_unroll;
                } else if (is_frag && inner.sfu_count >= 4u && inner.instr_count >= 40u) {
                    // Prevent 5x unroll I-cache bloat in heavy SFU/trig fragment raymarching loops.
                    loop->control = nir_loop_control_dont_unroll;
                }
                out->instr_count += inner.instr_count;
                out->exec_barriers += inner.exec_barriers;
                out->sfu_count += inner.sfu_count;
                out->has_nested_loop = true;
            }
        }
    };
    LoopStats top;
    scan(&impl->body, &top);
}

bool nir_has_loops(const nir_shader *nir) {
    const nir_function_impl *impl = nir_shader_get_entrypoint(const_cast<nir_shader *>(nir));
    if (!impl) {
        return false;
    }
    bool found = false;
    std::function<void(const struct exec_list *)> scan = [&](const struct exec_list *cf_list) {
        foreach_list_typed(const nir_cf_node, node, node, cf_list) {
            if (found) {
                return;
            }
            if (node->type == nir_cf_node_loop) {
                found = true;
                return;
            }
            if (node->type == nir_cf_node_if) {
                const nir_if *nif = nir_cf_node_as_if(node);
                scan(&nif->then_list);
                scan(&nif->else_list);
            }
        }
    };
    scan(&impl->body);
    return found;
}

void split_64bit_phis_to_u32(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return;
    }
    nir_builder b = nir_builder_create(impl);
    bool progress = false;

    nir_foreach_block(block, impl) {
        std::vector<nir_phi_instr *> phis64;
        nir_foreach_phi(phi, block) {
            if (phi->def.bit_size == 64u && phi->def.num_components >= 1u && phi->def.num_components <= 4u) {
                phis64.push_back(phi);
            }
        }
        for (nir_phi_instr *phi : phis64) {
            const unsigned comps = phi->def.num_components;
            nir_def *packed_comps[4] {};
            for (unsigned c = 0u; c < comps; ++c) {
                nir_phi_instr *phi_lo = nir_phi_instr_create(nir);
                nir_phi_instr *phi_hi = nir_phi_instr_create(nir);
                nir_def_init(&phi_lo->instr, &phi_lo->def, 1u, 32u);
                nir_def_init(&phi_hi->instr, &phi_hi->def, 1u, 32u);

                nir_foreach_phi_src(psrc, phi) {
                    b.cursor = nir_after_block_before_jump(psrc->pred);
                    nir_def *src_val = psrc->src.ssa;
                    if (comps > 1u) {
                        src_val = nir_channel(&b, src_val, c);
                    }
                    nir_def *lo = nir_unpack_64_2x32_split_x(&b, src_val);
                    nir_def *hi = nir_unpack_64_2x32_split_y(&b, src_val);
                    nir_phi_instr_add_src(phi_lo, psrc->pred, lo);
                    nir_phi_instr_add_src(phi_hi, psrc->pred, hi);
                }

                nir_instr_insert(nir_before_instr(&phi->instr), &phi_lo->instr);
                nir_instr_insert(nir_before_instr(&phi->instr), &phi_hi->instr);

                b.cursor = nir_after_phis(block);
                packed_comps[c] = nir_pack_64_2x32_split(&b, &phi_lo->def, &phi_hi->def);
            }

            b.cursor = nir_after_phis(block);
            nir_def *rep = (comps == 1u) ? packed_comps[0] : nir_vec(&b, packed_comps, comps);
            nir_def_rewrite_uses(&phi->def, rep);
            nir_instr_remove(&phi->instr);
            progress = true;
        }
    }

    nir_progress(progress, impl, nir_metadata_control_flow);
}

// Fuse 4-way 8-bit integer dot-product-accumulate trees into native DP4A (IDP.4A) on SM75+.
bool nvair_opt_fuse_dp4a(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }

    struct ByteOperand {
        nir_def *byte8 = nullptr;
        nir_def *pack32 = nullptr;
        int lane = -1;
        bool is_signed = false;
        bool is_const = false;
        int32_t const_val = 0;
        bool valid = false;
    };

    auto match_byte_op = [](nir_def *d) -> ByteOperand {
        ByteOperand out;
        if (!d || d->bit_size != 32u || d->num_components != 1u) {
            return out;
        }
        nir_instr *ins = nir_def_instr(d);
        if (ins->type == nir_instr_type_load_const) {
            const int32_t c = static_cast<int32_t>(nir_const_value_as_int(nir_instr_as_load_const(ins)->value[0], 32u));
            if (c >= -128 && c <= 255) {
                out.is_const = true;
                out.const_val = c;
                out.is_signed = (c < 0);
                out.valid = true;
            }
            return out;
        }
        if (ins->type != nir_instr_type_alu) {
            return out;
        }
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        auto src_scalar = [](const nir_alu_src &s) -> nir_def * {
            nir_def *sd = s.src.ssa;
            if (!sd || sd->num_components != 1u) {
                return nullptr;
            }
            return sd;
        };
        if (alu->op == nir_op_i2i32 || alu->op == nir_op_u2u32) {
            nir_def *sd = alu->src[0].src.ssa;
            if (sd && sd->bit_size == 8u) {
                out.is_signed = (alu->op == nir_op_i2i32);
                if (sd->num_components == 1u) {
                    out.byte8 = sd;
                    out.valid = true;
                } else if (alu->src[0].swizzle[0] < sd->num_components) {
                    out.byte8 = sd;
                    out.lane = alu->src[0].swizzle[0];
                    out.valid = true;
                }
            }
            return out;
        }
        if (alu->op == nir_op_extract_i8 || alu->op == nir_op_extract_u8) {
            nir_def *p = src_scalar(alu->src[0]);
            if (p && p->bit_size == 32u && nir_src_is_const(alu->src[1].src)) {
                const uint32_t lane = static_cast<uint32_t>(nir_src_as_uint(alu->src[1].src));
                if (lane < 4u) {
                    out.pack32 = p;
                    out.lane = static_cast<int>(lane);
                    out.is_signed = (alu->op == nir_op_extract_i8);
                    out.valid = true;
                }
            }
            return out;
        }
        if (alu->op == nir_op_iand) {
            const bool c0 = nir_src_is_const(alu->src[0].src);
            const bool c1 = nir_src_is_const(alu->src[1].src);
            if (c0 != c1) {
                const uint32_t mask = static_cast<uint32_t>(nir_src_as_uint(c0 ? alu->src[0].src : alu->src[1].src));
                nir_def *v = src_scalar(c0 ? alu->src[1] : alu->src[0]);
                if (mask == 0xFFu && v && v->bit_size == 32u) {
                    nir_instr *vi = nir_def_instr(v);
                    if (vi->type == nir_instr_type_alu) {
                        nir_alu_instr *va = nir_instr_as_alu(vi);
                        if (va->op == nir_op_ushr && nir_src_is_const(va->src[1].src)) {
                            const uint32_t sh = static_cast<uint32_t>(nir_src_as_uint(va->src[1].src));
                            nir_def *p = src_scalar(va->src[0]);
                            if (p && p->bit_size == 32u && (sh == 8u || sh == 16u || sh == 24u)) {
                                out.pack32 = p;
                                out.lane = static_cast<int>(sh / 8u);
                                out.is_signed = false;
                                out.valid = true;
                                return out;
                            }
                        }
                    }
                    out.pack32 = v;
                    out.lane = 0;
                    out.is_signed = false;
                    out.valid = true;
                }
            }
            return out;
        }
        if (alu->op == nir_op_ushr && nir_src_is_const(alu->src[1].src)) {
            if (nir_src_as_uint(alu->src[1].src) == 24u) {
                nir_def *p = src_scalar(alu->src[0]);
                if (p && p->bit_size == 32u) {
                    out.pack32 = p;
                    out.lane = 3;
                    out.is_signed = false;
                    out.valid = true;
                }
            }
            return out;
        }
        if (alu->op == nir_op_ishr && nir_src_is_const(alu->src[1].src)) {
            if (nir_src_as_uint(alu->src[1].src) == 24u) {
                nir_def *v = src_scalar(alu->src[0]);
                if (v && v->bit_size == 32u) {
                    nir_instr *vi = nir_def_instr(v);
                    if (vi->type == nir_instr_type_alu) {
                        nir_alu_instr *va = nir_instr_as_alu(vi);
                        if (va->op == nir_op_ishl && nir_src_is_const(va->src[1].src)) {
                            const uint32_t sh = static_cast<uint32_t>(nir_src_as_uint(va->src[1].src));
                            nir_def *p = src_scalar(va->src[0]);
                            if (p && p->bit_size == 32u && (sh == 8u || sh == 16u || sh == 24u)) {
                                out.pack32 = p;
                                out.lane = static_cast<int>((24u - sh) / 8u);
                                out.is_signed = true;
                                out.valid = true;
                                return out;
                            }
                        }
                    }
                    out.pack32 = v;
                    out.lane = 3;
                    out.is_signed = true;
                    out.valid = true;
                }
            }
            return out;
        }
        return out;
    };

    auto fits_signedness = [](const ByteOperand &o, bool want_signed) -> bool {
        if (!o.valid) {
            return false;
        }
        if (o.is_const) {
            return want_signed ? (o.const_val >= -128 && o.const_val <= 127) : (o.const_val >= 0 && o.const_val <= 255);
        }
        return o.is_signed == want_signed;
    };

    auto materialize_byte8 = [](nir_builder &b, const ByteOperand &o) -> nir_def * {
        if (o.is_const) {
            return nir_imm_intN_t(&b, o.const_val & 0xFF, 8u);
        }
        if (o.byte8) {
            return (o.byte8->num_components == 1u) ? o.byte8 : nir_channel(&b, o.byte8, static_cast<unsigned>(o.lane));
        }
        nir_def *s = (o.lane > 0) ? nir_ushr_imm(&b, o.pack32, static_cast<unsigned>(o.lane * 8)) : o.pack32;
        return nir_u2u8(&b, s);
    };

    auto pack_four_bytes = [&](nir_builder &b, const ByteOperand ops[4]) -> nir_def * {
        if (ops[0].pack32 &&
            ops[0].lane == 0 &&
            ops[1].pack32 == ops[0].pack32 &&
            ops[1].lane == 1 &&
            ops[2].pack32 == ops[0].pack32 &&
            ops[2].lane == 2 &&
            ops[3].pack32 == ops[0].pack32 &&
            ops[3].lane == 3) {
            return ops[0].pack32;
        }
        if (ops[0].byte8 &&
            ops[0].byte8->num_components == 4u &&
            ops[0].lane == 0 &&
            ops[1].byte8 == ops[0].byte8 &&
            ops[1].lane == 1 &&
            ops[2].byte8 == ops[0].byte8 &&
            ops[2].lane == 2 &&
            ops[3].byte8 == ops[0].byte8 &&
            ops[3].lane == 3) {
            return nir_pack_32_4x8(&b, ops[0].byte8);
        }
        return nir_pack_32_4x8_split(&b,
                                     materialize_byte8(b, ops[0]),
                                     materialize_byte8(b, ops[1]),
                                     materialize_byte8(b, ops[2]),
                                     materialize_byte8(b, ops[3]));
    };

    bool total_progress = false;
    nir_builder b = nir_builder_create(impl);

    for (int iter = 0; iter < 4; ++iter) {
        bool progress = false;
        nir_foreach_block(block, impl) {
            nir_foreach_instr_reverse_safe(instr, block) {
                if (instr->type != nir_instr_type_alu) {
                    continue;
                }
                nir_alu_instr *root = nir_instr_as_alu(instr);
                if (root->op != nir_op_iadd || root->def.bit_size != 32u || root->def.num_components != 1u) {
                    continue;
                }

                struct AddLeaf {
                    nir_def *def;
                    uint8_t swiz;
                };
                std::vector<AddLeaf> leaves;
                auto collect = [&](auto &&self, nir_def *d, uint8_t swiz, int depth) -> void {
                    if (leaves.size() >= 32u || depth > 16 || d->num_components != 1u) {
                        leaves.push_back({d, swiz});
                        return;
                    }
                    nir_instr *di = nir_def_instr(d);
                    if (di->block == block && di->type == nir_instr_type_alu) {
                        nir_alu_instr *da = nir_instr_as_alu(di);
                        if (da->op == nir_op_iadd &&
                            da->def.bit_size == 32u &&
                            da->def.num_components == 1u &&
                            (d == &root->def || list_is_singular(&d->uses))) {
                            self(self, da->src[0].src.ssa, da->src[0].swizzle[0], depth + 1);
                            self(self, da->src[1].src.ssa, da->src[1].swizzle[0], depth + 1);
                            return;
                        }
                    }
                    leaves.push_back({d, swiz});
                };
                collect(collect, &root->def, 0u, 0);
                if (leaves.size() < 4u) {
                    continue;
                }

                struct MulTerm {
                    size_t leaf_idx;
                    ByteOperand a;
                    ByteOperand b;
                };
                std::vector<MulTerm> muls;
                for (size_t i = 0u; i < leaves.size(); ++i) {
                    if (leaves[i].def->num_components != 1u) {
                        continue;
                    }
                    nir_instr *li = nir_def_instr(leaves[i].def);
                    if (li->type != nir_instr_type_alu) {
                        continue;
                    }
                    nir_alu_instr *la = nir_instr_as_alu(li);
                    if (la->op != nir_op_imul || la->def.bit_size != 32u || la->def.num_components != 1u) {
                        continue;
                    }
                    if (la->src[0].src.ssa->num_components != 1u || la->src[1].src.ssa->num_components != 1u) {
                        continue;
                    }
                    ByteOperand oa = match_byte_op(la->src[0].src.ssa);
                    ByteOperand ob = match_byte_op(la->src[1].src.ssa);
                    if (oa.valid && ob.valid && !(oa.is_const && ob.is_const)) {
                        muls.push_back({i, oa, ob});
                    }
                }
                if (muls.size() < 4u) {
                    continue;
                }

                auto op_src_key = [](const ByteOperand &o) -> const void * {
                    if (o.pack32)
                        return o.pack32;
                    if (o.byte8 && o.byte8->num_components == 4u)
                        return o.byte8;
                    return nullptr;
                };

                bool fused = false;
                const bool modes[3][2] {{true, true}, {false, false}, {true, false}};
                for (int mi = 0; mi < 3 && !fused; ++mi) {
                    const bool want_sa = modes[mi][0];
                    const bool want_sb = modes[mi][1];
                    using Candidate = std::tuple<size_t, ByteOperand, ByteOperand>;
                    std::vector<Candidate> compat;
                    for (const auto &mt : muls) {
                        if (fits_signedness(mt.a, want_sa) && fits_signedness(mt.b, want_sb)) {
                            compat.emplace_back(mt.leaf_idx, mt.a, mt.b);
                        } else if (fits_signedness(mt.b, want_sa) && fits_signedness(mt.a, want_sb)) {
                            compat.emplace_back(mt.leaf_idx, mt.b, mt.a);
                        }
                    }
                    if (compat.size() < 4u) {
                        continue;
                    }

                    // Prefer 4 terms sharing the same packed/vec4 source words across lanes 0..3
                    // so IDP.4A consumes registers directly with zero PRMT packing overhead.
                    std::vector<Candidate> picked;
                    for (size_t i = 0u; i < compat.size() && picked.size() < 4u; ++i) {
                        const void *ka = op_src_key(std::get<1>(compat[i]));
                        const void *kb = op_src_key(std::get<2>(compat[i]));
                        if (!ka && !kb) {
                            continue;
                        }
                        std::vector<Candidate> grp;
                        uint32_t seen_lanes = 0u;
                        for (size_t j = 0u; j < compat.size() && grp.size() < 4u; ++j) {
                            const auto &ca = std::get<1>(compat[j]);
                            const auto &cb = std::get<2>(compat[j]);
                            const bool match_a = (ka && op_src_key(ca) == ka);
                            const bool match_b = (kb && op_src_key(cb) == kb);
                            if (ka && kb) {
                                if (!(match_a && match_b)) {
                                    // Also allow swapped (a,b) when both sides share same signedness.
                                    if (!(want_sa == want_sb && op_src_key(cb) == ka && op_src_key(ca) == kb)) {
                                        continue;
                                    }
                                    const int lane = (cb.lane >= 0) ? cb.lane : ca.lane;
                                    if (lane >= 0 && lane < 4 && (seen_lanes & (1u << lane)) == 0u) {
                                        seen_lanes |= (1u << lane);
                                        grp.emplace_back(std::get<0>(compat[j]), cb, ca);
                                    }
                                    continue;
                                }
                            } else if (ka ? !match_a : !match_b) {
                                continue;
                            }
                            const int lane = (ka ? ca.lane : cb.lane);
                            if (lane >= 0 && lane < 4 && (seen_lanes & (1u << lane)) == 0u) {
                                seen_lanes |= (1u << lane);
                                grp.push_back(compat[j]);
                            }
                        }
                        if (grp.size() == 4u) {
                            picked = std::move(grp);
                            break;
                        }
                    }
                    if (picked.size() < 4u) {
                        picked.assign(compat.begin(), compat.begin() + 4);
                    }

                    std::sort(picked.begin(), picked.end(), [](const auto &x, const auto &y) {
                        const int lx = (std::get<1>(x).lane >= 0) ? std::get<1>(x).lane : std::get<2>(x).lane;
                        const int ly = (std::get<1>(y).lane >= 0) ? std::get<1>(y).lane : std::get<2>(y).lane;
                        return lx < ly;
                    });

                    ByteOperand ops_a[4];
                    ByteOperand ops_b[4];
                    std::vector<bool> used_leaf(leaves.size(), false);
                    for (int k = 0; k < 4; ++k) {
                        used_leaf[std::get<0>(picked[k])] = true;
                        ops_a[k] = std::get<1>(picked[k]);
                        ops_b[k] = std::get<2>(picked[k]);
                    }

                    b.cursor = nir_before_instr(&root->instr);
                    nir_def *pa = pack_four_bytes(b, ops_a);
                    nir_def *pb = pack_four_bytes(b, ops_b);
                    nir_def *acc = nullptr;
                    for (size_t i = 0u; i < leaves.size(); ++i) {
                        if (!used_leaf[i]) {
                            nir_def *lv = (leaves[i].def->num_components == 1u)
                                              ? leaves[i].def
                                              : nir_channel(&b, leaves[i].def, leaves[i].swiz);
                            acc = acc ? nir_iadd(&b, acc, lv) : lv;
                        }
                    }
                    if (!acc) {
                        acc = nir_imm_int(&b, 0);
                    }
                    nir_def *dot = nullptr;
                    if (want_sa && want_sb) {
                        dot = nir_sdot_4x8_iadd(&b, pa, pb, acc);
                    } else if (!want_sa && !want_sb) {
                        dot = nir_udot_4x8_uadd(&b, pa, pb, acc);
                    } else {
                        dot = nir_sudot_4x8_iadd(&b, pa, pb, acc);
                    }
                    nir_def_replace(&root->def, dot);
                    fused = true;
                    progress = true;
                    total_progress = true;
                }
            }
        }
        if (!progress) {
            break;
        }
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
    }
    return total_progress;
}

// Hoist disjoint bit-OR constants out of 32->64-bit address extensions so NIR can fold offsets and vectorize.
bool nvair_opt_canonicalize_disjoint_ior_addr(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }
    auto match_disjoint_ior = [](nir_def *d, nir_def **out_x, uint64_t &out_c) -> bool {
        if (!d || d->bit_size != 32u || d->num_components != 1u) {
            return false;
        }
        nir_instr *ins = nir_def_instr(d);
        if (ins->type != nir_instr_type_alu) {
            return false;
        }
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        if (alu->op != nir_op_ior) {
            return false;
        }
        nir_def *var_side = nullptr;
        uint64_t cval = 0;
        if (nir_src_is_const(alu->src[1].src)) {
            var_side = alu->src[0].src.ssa;
            cval = nir_const_value_as_uint(
                nir_instr_as_load_const(nir_def_instr(alu->src[1].src.ssa))->value[alu->src[1].swizzle[0]], 32u);
        } else if (nir_src_is_const(alu->src[0].src)) {
            var_side = alu->src[1].src.ssa;
            cval = nir_const_value_as_uint(
                nir_instr_as_load_const(nir_def_instr(alu->src[0].src.ssa))->value[alu->src[0].swizzle[0]], 32u);
        } else {
            return false;
        }
        if (cval == 0ULL ||
            (cval & 0x80000000ULL) != 0ULL ||
            !var_side ||
            var_side->bit_size != 32u ||
            var_side->num_components != 1u) {
            return false;
        }
        nir_instr *vins = nir_def_instr(var_side);
        if (vins->type != nir_instr_type_alu) {
            return false;
        }
        nir_alu_instr *valu = nir_instr_as_alu(vins);
        if (valu->op == nir_op_ishl && nir_src_is_const(valu->src[1].src)) {
            const uint64_t sh =
                nir_const_value_as_uint(
                    nir_instr_as_load_const(nir_def_instr(valu->src[1].src.ssa))->value[valu->src[1].swizzle[0]],
                    valu->src[1].src.ssa->bit_size) &
                31u;
            if (sh > 0 && sh < 32 && cval < (1ULL << sh)) {
                *out_x = var_side;
                out_c = cval;
                return true;
            }
        } else if (valu->op == nir_op_iand) {
            uint64_t mask = 0;
            bool has_mask = false;
            if (nir_src_is_const(valu->src[1].src)) {
                mask = nir_const_value_as_uint(
                    nir_instr_as_load_const(nir_def_instr(valu->src[1].src.ssa))->value[valu->src[1].swizzle[0]], 32u);
                has_mask = true;
            } else if (nir_src_is_const(valu->src[0].src)) {
                mask = nir_const_value_as_uint(
                    nir_instr_as_load_const(nir_def_instr(valu->src[0].src.ssa))->value[valu->src[0].swizzle[0]], 32u);
                has_mask = true;
            }
            if (has_mask && (mask & cval) == 0ULL) {
                *out_x = var_side;
                out_c = cval;
                return true;
            }
        }
        return false;
    };

    bool progress = false;
    nir_builder b = nir_builder_create(impl);
    nir_foreach_block(block, impl) {
        nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu) {
                continue;
            }
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if ((alu->op != nir_op_u2u64 && alu->op != nir_op_i2i64) ||
                alu->def.num_components != 1u ||
                alu->def.bit_size != 64u) {
                continue;
            }
            nir_def *x = nullptr;
            uint64_t c = 0;
            if (!match_disjoint_ior(alu->src[0].src.ssa, &x, c)) {
                continue;
            }
            b.cursor = nir_before_instr(instr);
            nir_def *ext = (alu->op == nir_op_u2u64) ? nir_u2u64(&b, x) : nir_i2i64(&b, x);
            nir_def *rep = nir_iadd_imm(&b, ext, static_cast<int64_t>(c));
            nir_def_replace(&alu->def, rep);
            progress = true;
        }
    }
    if (progress) {
        nir_opt_algebraic(nir);
        nir_opt_constant_folding(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
    return progress;
}

// Fold cmat_mov_transpose_nv(cmat_load_shared_nv) into flipped-layout LDSM (M88 <-> MT88).
bool nvair_opt_fold_ldsm_movm(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }
    std::vector<nir_intrinsic_instr *> ldsms;
    nir_foreach_block(block, impl) {
        nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) {
                continue;
            }
            nir_intrinsic_instr *ldsm = nir_instr_as_intrinsic(instr);
            if (ldsm->intrinsic == nir_intrinsic_cmat_load_shared_nv &&
                nir_intrinsic_num_matrices(ldsm) == 1u &&
                ldsm->def.num_components == 2u &&
                ldsm->def.bit_size == 16u &&
                !list_is_empty(&ldsm->def.uses)) {
                ldsms.push_back(ldsm);
            }
        }
    }
    bool progress = false;
    for (nir_intrinsic_instr *ldsm : ldsms) {
        enum glsl_matrix_layout cur_layout = nir_intrinsic_matrix_layout(ldsm);
        if (cur_layout != GLSL_MATRIX_LAYOUT_ROW_MAJOR && cur_layout != GLSL_MATRIX_LAYOUT_COLUMN_MAJOR) {
            continue;
        }
        std::vector<nir_intrinsic_instr *> movms;
        bool all_movm = true;
        nir_foreach_use(u, &ldsm->def) {
            if (nir_src_is_if(u)) {
                all_movm = false;
                break;
            }
            nir_instr *ui = nir_src_use_instr(u);
            if (ui->type != nir_instr_type_intrinsic) {
                all_movm = false;
                break;
            }
            nir_intrinsic_instr *m = nir_instr_as_intrinsic(ui);
            if (m->intrinsic != nir_intrinsic_cmat_mov_transpose_nv) {
                all_movm = false;
                break;
            }
            movms.push_back(m);
        }
        if (!all_movm || movms.empty()) {
            continue;
        }
        nir_intrinsic_set_matrix_layout(ldsm,
                                        cur_layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                                                                                   : GLSL_MATRIX_LAYOUT_ROW_MAJOR);
        for (nir_intrinsic_instr *m : movms) {
            nir_def_replace(&m->def, &ldsm->def);
        }
        progress = true;
    }
    if (progress) {
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
    }
    return progress;
}

// Fuse pairs of half-tile FP16 M16N8K8 cmat_muladd_nv sharing B into one full M16N8K8 (SM75+).
bool nvair_opt_fuse_hmma_m16(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }

    constexpr uint32_t kCmatM16N8K8Float = 3u;
    const uint32_t kExpectedFlags = kCmatM16N8K8Float |
                                    ((static_cast<uint32_t>(GLSL_TYPE_FLOAT16) & 0x1Fu) << 3) |
                                    ((static_cast<uint32_t>(GLSL_TYPE_FLOAT16) & 0x1Fu) << 8);

    struct HalfComp {
        nir_def *ssa = nullptr;
        unsigned swiz = 0;
        bool is_const = false;
        uint64_t const_bits = 0;
    };

    auto src_comp_is_zero = [](const nir_alu_src &asrc) -> bool {
        if (!nir_src_is_const(asrc.src)) {
            return false;
        }
        nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(asrc.src.ssa));
        return nir_const_value_as_uint(lc->value[asrc.swizzle[0]], asrc.src.ssa->bit_size) == 0ULL;
    };

    auto extract_half_tile = [&](nir_def *v, HalfComp &c0, HalfComp &c1) -> bool {
        if (!v || v->num_components != 4u) {
            return false;
        }
        nir_instr *vi = nir_def_instr(v);
        if (vi->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(vi);
            if (nir_const_value_as_uint(lc->value[2], v->bit_size) != 0ULL ||
                nir_const_value_as_uint(lc->value[3], v->bit_size) != 0ULL) {
                return false;
            }
            c0 = HalfComp {nullptr, 0u, true, nir_const_value_as_uint(lc->value[0], v->bit_size)};
            c1 = HalfComp {nullptr, 0u, true, nir_const_value_as_uint(lc->value[1], v->bit_size)};
            return true;
        }
        if (vi->type != nir_instr_type_alu) {
            return false;
        }
        nir_alu_instr *va = nir_instr_as_alu(vi);
        if (va->op != nir_op_vec4 || !src_comp_is_zero(va->src[2]) || !src_comp_is_zero(va->src[3])) {
            return false;
        }
        c0 = HalfComp {va->src[0].src.ssa, va->src[0].swizzle[0], false, 0ULL};
        c1 = HalfComp {va->src[1].src.ssa, va->src[1].swizzle[0], false, 0ULL};
        return true;
    };

    auto same_b_operand = [](nir_def *b0, nir_def *b1) -> bool {
        if (b0 == b1) {
            return true;
        }
        nir_instr *i0 = nir_def_instr(b0);
        nir_instr *i1 = nir_def_instr(b1);
        if (i0->type == nir_instr_type_intrinsic && i1->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *m0 = nir_instr_as_intrinsic(i0);
            nir_intrinsic_instr *m1 = nir_instr_as_intrinsic(i1);
            if (m0->intrinsic == nir_intrinsic_cmat_mov_transpose_nv &&
                m1->intrinsic == nir_intrinsic_cmat_mov_transpose_nv &&
                m0->src[0].ssa == m1->src[0].ssa) {
                return true;
            }
        }
        return false;
    };

    auto materialize_half = [](nir_builder &b, const HalfComp &hc, unsigned bits) -> nir_def * {
        if (hc.is_const) {
            return nir_imm_intN_t(&b, static_cast<int64_t>(hc.const_bits), bits);
        }
        return nir_channel(&b, hc.ssa, hc.swiz);
    };

    bool total_progress = false;
    nir_builder b = nir_builder_create(impl);

    for (unsigned round = 0; round < 256u; ++round) {
        bool round_progress = false;
        nir_foreach_block(block, impl) {
            std::vector<nir_instr *> instrs;
            std::unordered_map<nir_instr *, uint32_t> ord;
            std::vector<nir_intrinsic_instr *> cands;
            nir_foreach_instr(ins, block) {
                uint32_t idx = static_cast<uint32_t>(instrs.size());
                ord[ins] = idx;
                instrs.push_back(ins);
                if (ins->type == nir_instr_type_intrinsic) {
                    nir_intrinsic_instr *m = nir_instr_as_intrinsic(ins);
                    if (m->intrinsic == nir_intrinsic_cmat_muladd_nv &&
                        nir_intrinsic_flags(m) == kExpectedFlags &&
                        m->def.num_components == 4u &&
                        (m->def.bit_size == 16u || m->def.bit_size == 32u) &&
                        m->src[0].ssa->num_components == 4u &&
                        m->src[1].ssa->num_components == 2u &&
                        m->src[2].ssa->num_components == 4u &&
                        (nir_def_components_read(&m->def) & ~0x3u) == 0u) {
                        cands.push_back(m);
                    }
                }
            }
            if (cands.size() < 2u) {
                continue;
            }

            auto has_barrier_in = [&](uint32_t lo, uint32_t hi) -> bool {
                for (uint32_t k = lo; k < hi && k < instrs.size(); ++k) {
                    if (instrs[k]->type == nir_instr_type_intrinsic &&
                        nir_instr_as_intrinsic(instrs[k])->intrinsic == nir_intrinsic_barrier) {
                        return true;
                    }
                }
                return false;
            };

            auto depends_on_in_block =
                [&](const std::vector<nir_def *> &roots, nir_instr *target, uint32_t min_ord) -> bool {
                std::unordered_set<nir_instr *> visited;
                std::vector<nir_instr *> stack;
                for (nir_def *d : roots) {
                    if (!d) {
                        continue;
                    }
                    nir_instr *di = nir_def_instr(d);
                    if (di == target) {
                        return true;
                    }
                    if (di->block == block && ord[di] >= min_ord && visited.insert(di).second) {
                        stack.push_back(di);
                    }
                }
                while (!stack.empty()) {
                    nir_instr *cur = stack.back();
                    stack.pop_back();
                    bool found = false;
                    struct Ctx {
                        nir_block *blk;
                        nir_instr *tgt;
                        uint32_t min_o;
                        std::unordered_map<nir_instr *, uint32_t> *ord_map;
                        std::unordered_set<nir_instr *> *vis;
                        std::vector<nir_instr *> *stk;
                        bool *hit;
                    } ctx {block, target, min_ord, &ord, &visited, &stack, &found};
                    nir_foreach_src(
                        cur,
                        [](nir_src *s, void *state) -> bool {
                            auto *c = static_cast<Ctx *>(state);
                            nir_instr *si = nir_def_instr(s->ssa);
                            if (si == c->tgt) {
                                *c->hit = true;
                                return false;
                            }
                            if (si->block == c->blk && (*c->ord_map)[si] >= c->min_o && c->vis->insert(si).second) {
                                c->stk->push_back(si);
                            }
                            return true;
                        },
                        &ctx);
                    if (found) {
                        return true;
                    }
                }
                return false;
            };

            bool fused_in_block = false;
            for (size_t i = 0; i < cands.size() && !fused_in_block; ++i) {
                nir_intrinsic_instr *m_top = cands[i];
                HalfComp a_top0, a_top1, c_top0, c_top1;
                if (!extract_half_tile(m_top->src[0].ssa, a_top0, a_top1) ||
                    !extract_half_tile(m_top->src[2].ssa, c_top0, c_top1)) {
                    continue;
                }
                const uint32_t top_ord = ord[&m_top->instr];
                for (size_t j = i + 1; j < cands.size(); ++j) {
                    nir_intrinsic_instr *m_bot = cands[j];
                    if (m_bot->def.bit_size != m_top->def.bit_size ||
                        !same_b_operand(m_top->src[1].ssa, m_bot->src[1].ssa)) {
                        continue;
                    }
                    HalfComp a_bot0, a_bot1, c_bot0, c_bot1;
                    if (!extract_half_tile(m_bot->src[0].ssa, a_bot0, a_bot1) ||
                        !extract_half_tile(m_bot->src[2].ssa, c_bot0, c_bot1)) {
                        continue;
                    }
                    const uint32_t bot_ord = ord[&m_bot->instr];
                    if (has_barrier_in(top_ord + 1u, bot_ord)) {
                        break;
                    }
                    std::vector<nir_def *> bot_roots {
                        a_bot0.ssa, a_bot1.ssa, c_bot0.ssa, c_bot1.ssa, m_bot->src[1].ssa};
                    if (depends_on_in_block(bot_roots, &m_top->instr, top_ord)) {
                        continue;
                    }

                    nir_def *shared_b = m_top->src[1].ssa;
                    nir_def *all_inputs[] {
                        a_top0.ssa,
                        a_top1.ssa,
                        a_bot0.ssa,
                        a_bot1.ssa,
                        shared_b,
                        c_top0.ssa,
                        c_top1.ssa,
                        c_bot0.ssa,
                        c_bot1.ssa,
                    };
                    uint32_t min_ins_ord = 0u;
                    for (nir_def *d : all_inputs) {
                        if (d && nir_def_instr(d)->block == block) {
                            min_ins_ord = std::max(min_ins_ord, ord[nir_def_instr(d)] + 1u);
                        }
                    }
                    uint32_t max_ins_ord = static_cast<uint32_t>(instrs.size());
                    auto clamp_uses = [&](nir_def *d) {
                        nir_foreach_use(u, d) {
                            if (!nir_src_is_if(u) && nir_src_use_instr(u)->block == block) {
                                max_ins_ord = std::min(max_ins_ord, ord[nir_src_use_instr(u)]);
                            }
                        }
                    };
                    clamp_uses(&m_top->def);
                    clamp_uses(&m_bot->def);
                    if (min_ins_ord > max_ins_ord) {
                        continue;
                    }
                    uint32_t ins_ord = std::min(bot_ord, max_ins_ord);
                    if (ins_ord < min_ins_ord) {
                        ins_ord = min_ins_ord;
                    }
                    const uint32_t span_lo = std::min(top_ord, ins_ord);
                    const uint32_t span_hi = std::max(bot_ord, ins_ord);
                    if (has_barrier_in(span_lo + 1u, span_hi)) {
                        continue;
                    }

                    b.cursor = (ins_ord < instrs.size()) ? nir_before_instr(instrs[ins_ord]) : nir_after_block(block);
                    const unsigned dst_bits = m_top->def.bit_size;
                    nir_def *fused_a = nir_vec4(&b,
                                                materialize_half(b, a_top0, 16u),
                                                materialize_half(b, a_top1, 16u),
                                                materialize_half(b, a_bot0, 16u),
                                                materialize_half(b, a_bot1, 16u));
                    nir_def *fused_c = nir_vec4(&b,
                                                materialize_half(b, c_top0, dst_bits),
                                                materialize_half(b, c_top1, dst_bits),
                                                materialize_half(b, c_bot0, dst_bits),
                                                materialize_half(b, c_bot1, dst_bits));

                    nir_intrinsic_instr *fused = nir_intrinsic_instr_create(nir, nir_intrinsic_cmat_muladd_nv);
                    fused->num_components = 4;
                    fused->src[0] = nir_src_for_ssa(fused_a);
                    fused->src[1] = nir_src_for_ssa(shared_b);
                    fused->src[2] = nir_src_for_ssa(fused_c);
                    nir_intrinsic_set_flags(fused, kExpectedFlags);
                    nir_def_init(&fused->instr, &fused->def, 4, dst_bits);
                    nir_builder_instr_insert(&b, &fused->instr);

                    nir_def *zd = nir_imm_intN_t(&b, 0, dst_bits);
                    nir_def *bot_view =
                        nir_vec4(&b, nir_channel(&b, &fused->def, 2), nir_channel(&b, &fused->def, 3), zd, zd);
                    nir_def_replace(&m_top->def, &fused->def);
                    nir_def_replace(&m_bot->def, bot_view);
                    fused_in_block = true;
                    round_progress = true;
                    total_progress = true;
                    break;
                }
            }
        }
        if (!round_progress) {
            break;
        }
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
    }
    return total_progress;
}

// Fuse chained FP16 M16N8K8 cmat_muladd_nv pairs into native M16N8K16 (HMMA.16816) on SM80+.
bool nvair_opt_fuse_hmma_k16(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }

    constexpr uint32_t kCmatM16N8K8Float = 3u;
    constexpr uint32_t kCmatM16N8K16Float = 4u;
    const uint32_t kExpectedFlags = kCmatM16N8K8Float |
                                    ((static_cast<uint32_t>(GLSL_TYPE_FLOAT16) & 0x1Fu) << 3) |
                                    ((static_cast<uint32_t>(GLSL_TYPE_FLOAT16) & 0x1Fu) << 8);
    const uint32_t kFusedFlags = kCmatM16N8K16Float |
                                 ((static_cast<uint32_t>(GLSL_TYPE_FLOAT16) & 0x1Fu) << 3) |
                                 ((static_cast<uint32_t>(GLSL_TYPE_FLOAT16) & 0x1Fu) << 8);

    auto resolve_chained_mma = [&](nir_def *c2_def,
                                   nir_block *block,
                                   nir_intrinsic_instr **out_mma1,
                                   nir_instr **out_vec_wrapper,
                                   bool *out_half_tile) -> bool {
        *out_mma1 = nullptr;
        *out_vec_wrapper = nullptr;
        *out_half_tile = false;
        nir_instr *ci = nir_def_instr(c2_def);
        if (ci->block != block) {
            return false;
        }
        if (ci->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *m1 = nir_instr_as_intrinsic(ci);
            if (m1->intrinsic == nir_intrinsic_cmat_muladd_nv &&
                nir_intrinsic_flags(m1) == kExpectedFlags &&
                list_is_singular(&m1->def.uses)) {
                *out_mma1 = m1;
                return true;
            }
            return false;
        }
        if (ci->type != nir_instr_type_alu) {
            return false;
        }
        nir_alu_instr *va = nir_instr_as_alu(ci);
        if (va->op != nir_op_vec4 || !list_is_singular(&va->def.uses)) {
            return false;
        }
        // Match either half-tile vec4(mma1.x, mma1.y, 0, 0) or full-tile vec4(mma1.x, mma1.y, mma1.z, mma1.w).
        nir_def *s0 = va->src[0].src.ssa;
        nir_def *s1 = va->src[1].src.ssa;
        if (!s0 || s0 != s1 || va->src[0].swizzle[0] != 0u || va->src[1].swizzle[0] != 1u) {
            return false;
        }
        const bool full_tile = (va->src[2].src.ssa == s0 &&
                                va->src[3].src.ssa == s0 &&
                                va->src[2].swizzle[0] == 2u &&
                                va->src[3].swizzle[0] == 3u);
        const bool half_tile =
            !full_tile &&
            nir_src_is_const(va->src[2].src) &&
            nir_src_is_const(va->src[3].src) &&
            nir_const_value_as_uint(
                nir_instr_as_load_const(nir_def_instr(va->src[2].src.ssa))->value[va->src[2].swizzle[0]],
                va->src[2].src.ssa->bit_size) == 0ULL &&
            nir_const_value_as_uint(
                nir_instr_as_load_const(nir_def_instr(va->src[3].src.ssa))->value[va->src[3].swizzle[0]],
                va->src[3].src.ssa->bit_size) == 0ULL;
        if (!full_tile && !half_tile) {
            return false;
        }
        nir_instr *mi = nir_def_instr(s0);
        if (mi->block != block || mi->type != nir_instr_type_intrinsic) {
            return false;
        }
        nir_intrinsic_instr *m1 = nir_instr_as_intrinsic(mi);
        if (m1->intrinsic != nir_intrinsic_cmat_muladd_nv || nir_intrinsic_flags(m1) != kExpectedFlags) {
            return false;
        }
        nir_foreach_use(u, &m1->def) {
            if (nir_src_is_if(u) || nir_src_use_instr(u) != &va->instr) {
                return false;
            }
        }
        *out_mma1 = m1;
        *out_vec_wrapper = &va->instr;
        *out_half_tile = half_tile;
        return true;
    };

    bool progress = false;
    nir_builder b = nir_builder_create(impl);
    nir_foreach_block(block, impl) {
        nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) {
                continue;
            }
            nir_intrinsic_instr *mma2 = nir_instr_as_intrinsic(instr);
            if (mma2->intrinsic != nir_intrinsic_cmat_muladd_nv ||
                nir_intrinsic_flags(mma2) != kExpectedFlags ||
                mma2->src[0].ssa->num_components != 4u ||
                mma2->src[1].ssa->num_components != 2u) {
                continue;
            }
            nir_intrinsic_instr *mma1 = nullptr;
            nir_instr *vec_wrap = nullptr;
            bool is_half_tile = false;
            if (!resolve_chained_mma(mma2->src[2].ssa, block, &mma1, &vec_wrap, &is_half_tile) || !mma1) {
                continue;
            }
            if (is_half_tile && ((nir_def_components_read(&mma2->def) & 0xCu) != 0u)) {
                continue;
            }
            if (mma1->def.bit_size != mma2->def.bit_size ||
                mma1->src[0].ssa->num_components != 4u ||
                mma1->src[1].ssa->num_components != 2u) {
                continue;
            }
            bool crossed_barrier = false;
            for (nir_instr *cur = nir_instr_next(&mma1->instr); cur && cur != &mma2->instr; cur = nir_instr_next(cur)) {
                if (cur->type == nir_instr_type_intrinsic &&
                    nir_instr_as_intrinsic(cur)->intrinsic == nir_intrinsic_barrier) {
                    crossed_barrier = true;
                    break;
                }
            }
            if (crossed_barrier) {
                continue;
            }

            b.cursor = nir_before_instr(&mma2->instr);
            nir_def *a0 = mma1->src[0].ssa;
            nir_def *a1 = mma2->src[0].ssa;
            nir_def *a_elems[8] {
                nir_channel(&b, a0, 0),
                nir_channel(&b, a0, 1),
                nir_channel(&b, a0, 2),
                nir_channel(&b, a0, 3),
                nir_channel(&b, a1, 0),
                nir_channel(&b, a1, 1),
                nir_channel(&b, a1, 2),
                nir_channel(&b, a1, 3),
            };
            nir_def *b0 = mma1->src[1].ssa;
            nir_def *b1 = mma2->src[1].ssa;
            nir_def *b_elems[4] {
                nir_channel(&b, b0, 0),
                nir_channel(&b, b0, 1),
                nir_channel(&b, b1, 0),
                nir_channel(&b, b1, 1),
            };

            nir_intrinsic_instr *fused = nir_intrinsic_instr_create(nir, nir_intrinsic_cmat_muladd_nv);
            fused->num_components = 4;
            fused->src[0] = nir_src_for_ssa(nir_vec(&b, a_elems, 8u));
            fused->src[1] = nir_src_for_ssa(nir_vec(&b, b_elems, 4u));
            fused->src[2] = nir_src_for_ssa(mma1->src[2].ssa);
            nir_intrinsic_set_flags(fused, kFusedFlags);
            nir_def_init(&fused->instr, &fused->def, 4, mma2->def.bit_size);
            nir_builder_instr_insert(&b, &fused->instr);

            nir_def_replace(&mma2->def, &fused->def);
            if (vec_wrap) {
                nir_instr_remove(vec_wrap);
            }
            nir_instr_remove(&mma1->instr);
            progress = true;
        }
    }
    if (progress) {
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
    }
    return progress;
}

// Coalesce 2 or 4 single-matrix 16-bit LDSM loads feeding a fused HMMA operand in a
// convergent basic block into LDSM.X2 / LDSM.X4 (matching NAK's OpLdsm mat_count 2/4).
// Returns the number of LDSM instructions eliminated (k - 1 per coalesced group).
uint32_t nvair_opt_coalesce_ldsm(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return 0u;
    }
    nir_divergence_analysis(nir);
    nir_metadata_require(impl, nir_metadata_instr_index);

    auto block_is_convergent = [](nir_block *block) -> bool {
        for (nir_cf_node *p = block->cf_node.parent; p && p->type != nir_cf_node_function; p = p->parent) {
            if (p->type == nir_cf_node_if) {
                if (nir_src_is_divergent(&nir_cf_node_as_if(p)->condition)) {
                    return false;
                }
            } else if (p->type == nir_cf_node_loop) {
                if (nir_loop_is_divergent(nir_cf_node_as_loop(p))) {
                    return false;
                }
            }
        }
        return true;
    };

    auto resolve_comp = [](nir_def *d, unsigned swiz, nir_def *&out_d, unsigned &out_s) {
        for (int depth = 0; depth < 8 && d; ++depth) {
            nir_instr *ni = nir_def_instr(d);
            if (ni->type != nir_instr_type_alu) {
                break;
            }
            nir_alu_instr *alu = nir_instr_as_alu(ni);
            if (alu->op == nir_op_mov) {
                swiz = alu->src[0].swizzle[swiz];
                d = alu->src[0].src.ssa;
            } else if (nir_op_is_vec(alu->op) && swiz < nir_op_infos[alu->op].num_inputs) {
                const unsigned next_s = alu->src[swiz].swizzle[0];
                d = alu->src[swiz].src.ssa;
                swiz = next_s;
            } else {
                break;
            }
        }
        out_d = d;
        out_s = swiz;
    };

    // Decompose a pbits-wide integer SSA expression into (sum of base*coeff) + const_off
    // so expressions differing by (a + c) * s + k unify and keep constant offsets outside CSE.
    auto extract_linear = [](auto &&self,
                             nir_def *d,
                             unsigned pbits,
                             uint64_t mask_bits,
                             std::unordered_map<nir_def *, uint64_t> &terms,
                             uint64_t &c,
                             uint64_t scale,
                             int depth) -> void {
        scale &= mask_bits;
        if (!d || scale == 0u) {
            return;
        }
        if (d->num_components != 1u || d->bit_size != pbits || depth >= 10) {
            terms[d] = (terms[d] + scale) & mask_bits;
            return;
        }
        nir_instr *ni = nir_def_instr(d);
        if (ni->type == nir_instr_type_load_const) {
            const uint64_t v = nir_const_value_as_uint(nir_instr_as_load_const(ni)->value[0], pbits);
            c = (c + scale * v) & mask_bits;
            return;
        }
        if (ni->type == nir_instr_type_alu) {
            nir_alu_instr *a = nir_instr_as_alu(ni);
            if (a->op == nir_op_mov && a->src[0].swizzle[0] == 0u) {
                self(self, a->src[0].src.ssa, pbits, mask_bits, terms, c, scale, depth + 1);
                return;
            }
            if (a->op == nir_op_iadd && a->src[0].swizzle[0] == 0u && a->src[1].swizzle[0] == 0u) {
                self(self, a->src[0].src.ssa, pbits, mask_bits, terms, c, scale, depth + 1);
                self(self, a->src[1].src.ssa, pbits, mask_bits, terms, c, scale, depth + 1);
                return;
            }
            if (a->op == nir_op_isub && a->src[0].swizzle[0] == 0u && a->src[1].swizzle[0] == 0u) {
                self(self, a->src[0].src.ssa, pbits, mask_bits, terms, c, scale, depth + 1);
                self(self, a->src[1].src.ssa, pbits, mask_bits, terms, c, (0ull - scale) & mask_bits, depth + 1);
                return;
            }
            if (a->op == nir_op_ishl && a->src[0].swizzle[0] == 0u && nir_src_is_const(a->src[1].src)) {
                const uint64_t sh = nir_alu_src_as_uint(a->src[1]) & (pbits - 1u);
                self(self, a->src[0].src.ssa, pbits, mask_bits, terms, c, (scale << sh) & mask_bits, depth + 1);
                return;
            }
            if (a->op == nir_op_imul) {
                if (nir_src_is_const(a->src[1].src) && a->src[0].swizzle[0] == 0u) {
                    const uint64_t k = nir_alu_src_as_uint(a->src[1]);
                    self(self, a->src[0].src.ssa, pbits, mask_bits, terms, c, (scale * k) & mask_bits, depth + 1);
                    return;
                }
                if (nir_src_is_const(a->src[0].src) && a->src[1].swizzle[0] == 0u) {
                    const uint64_t k = nir_alu_src_as_uint(a->src[0]);
                    self(self, a->src[1].src.ssa, pbits, mask_bits, terms, c, (scale * k) & mask_bits, depth + 1);
                    return;
                }
            }
        }
        terms[d] = (terms[d] + scale) & mask_bits;
    };

    auto canon_terms = [&](nir_def *d,
                           unsigned pbits,
                           uint64_t mask_bits,
                           std::vector<std::pair<nir_def *, uint64_t>> &out_terms,
                           uint64_t &out_c) {
        std::unordered_map<nir_def *, uint64_t> raw;
        out_c = 0u;
        extract_linear(extract_linear, d, pbits, mask_bits, raw, out_c, 1u, 0);
        out_terms.clear();
        for (const auto &kv : raw) {
            if ((kv.second & mask_bits) != 0u) {
                out_terms.emplace_back(kv.first, kv.second & mask_bits);
            }
        }
        std::sort(out_terms.begin(), out_terms.end(), [](const auto &x, const auto &y) {
            return x.first->index < y.first->index;
        });
    };

    auto emit_terms = [](nir_builder &b,
                         unsigned pbits,
                         const std::vector<std::pair<nir_def *, uint64_t>> &terms) -> nir_def * {
        nir_def *acc = nullptr;
        for (const auto &kv : terms) {
            nir_def *v = kv.first;
            if (kv.second != 1u) {
                v = nir_imul_imm(&b, v, static_cast<int64_t>(kv.second));
            }
            acc = acc ? nir_iadd(&b, acc, v) : v;
        }
        return acc ? acc : nir_imm_intN_t(&b, 0, pbits);
    };

    auto safe_between_ldsm = [](const nir_instr *ni) -> bool {
        if (ni->type == nir_instr_type_alu || ni->type == nir_instr_type_load_const ||
            ni->type == nir_instr_type_undef) {
            return true;
        }
        if (ni->type != nir_instr_type_intrinsic) {
            return false;
        }
        switch (nir_instr_as_intrinsic(ni)->intrinsic) {
        case nir_intrinsic_cmat_load_shared_nv:
        case nir_intrinsic_cmat_mov_transpose_nv:
        case nir_intrinsic_cmat_muladd_nv:
        case nir_intrinsic_load_shared:
        case nir_intrinsic_load_shared_nv:
        case nir_intrinsic_load_global:
        case nir_intrinsic_load_global_constant:
        case nir_intrinsic_load_global_nv:
        case nir_intrinsic_load_ubo:
        case nir_intrinsic_ldc_nv:
        case nir_intrinsic_ldcx_nv:
        case nir_intrinsic_load_subgroup_invocation:
        case nir_intrinsic_load_local_invocation_index:
        case nir_intrinsic_load_local_invocation_id:
            return true;
        default:
            return false;
        }
    };

    auto make_lane_bit_term = [](nir_builder &b, nir_def *lane, unsigned shift, int64_t delta, unsigned pbits)
        -> nir_def * {
        if (delta == 0) {
            return nullptr;
        }
        if (pbits == 64u && (delta > INT32_MAX || delta < INT32_MIN)) {
            nir_def *bit = nir_u2u64(&b, nir_iand_imm(&b, nir_ushr_imm(&b, lane, shift), 1));
            return nir_imul_imm(&b, bit, delta);
        }
        const uint64_t mask = 1ull << shift;
        nir_def *val = nullptr;
        if (delta > 0 && static_cast<uint64_t>(delta) == mask) {
            val = nir_iand_imm(&b, lane, static_cast<int64_t>(mask));
        } else if (delta > 0 && (static_cast<uint64_t>(delta) & (mask - 1ull)) == 0ull) {
            nir_def *masked = nir_iand_imm(&b, lane, static_cast<int64_t>(mask));
            val = nir_imul_imm(&b, masked, delta / static_cast<int64_t>(mask));
        } else {
            nir_def *bit = nir_iand_imm(&b, nir_ushr_imm(&b, lane, shift), 1);
            val = nir_imul_imm(&b, bit, delta);
        }
        if (pbits == 64u) {
            return (delta < 0) ? nir_i2i64(&b, val) : nir_u2u64(&b, val);
        }
        return val;
    };

    std::vector<nir_intrinsic_instr *> mmas;
    nir_foreach_block(block, impl) {
        if (!block_is_convergent(block)) {
            continue;
        }
        nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_cmat_muladd_nv) {
                mmas.push_back(nir_instr_as_intrinsic(instr));
            }
        }
    }
    if (mmas.empty()) {
        return false;
    }

    std::unordered_set<nir_instr *> erased;
    nir_builder b = nir_builder_create(impl);
    uint32_t eliminated = 0u;

    auto try_coalesce_src = [&](nir_block *block, nir_def *src_def) {
        if (!src_def || src_def->bit_size != 16u ||
            (src_def->num_components != 4u && src_def->num_components != 8u)) {
            return;
        }
        const unsigned k = src_def->num_components / 2u;
        nir_intrinsic_instr *m[4] {};
        for (unsigned i = 0u; i < k; ++i) {
            nir_def *d0 = nullptr;
            nir_def *d1 = nullptr;
            unsigned s0 = 0u;
            unsigned s1 = 0u;
            resolve_comp(src_def, i * 2u, d0, s0);
            resolve_comp(src_def, i * 2u + 1u, d1, s1);
            if (!d0 || d0 != d1 || s0 != 0u || s1 != 1u || d0->num_components != 2u || d0->bit_size != 16u) {
                return;
            }
            nir_instr *di = nir_def_instr(d0);
            if (di->type != nir_instr_type_intrinsic || di->block != block || erased.count(di)) {
                return;
            }
            nir_intrinsic_instr *li = nir_instr_as_intrinsic(di);
            if (li->intrinsic != nir_intrinsic_cmat_load_shared_nv || nir_intrinsic_num_matrices(li) != 1u) {
                return;
            }
            for (unsigned j = 0u; j < i; ++j) {
                if (m[j] == li) {
                    return;
                }
            }
            m[i] = li;
        }
        const enum glsl_matrix_layout layout = nir_intrinsic_matrix_layout(m[0]);
        if (layout != GLSL_MATRIX_LAYOUT_ROW_MAJOR && layout != GLSL_MATRIX_LAYOUT_COLUMN_MAJOR) {
            return;
        }
        const int base_imm = nir_intrinsic_base(m[0]);
        nir_def *uaddr = m[0]->src[1].ssa;
        const unsigned pbits = m[0]->src[0].ssa->bit_size;
        if (pbits != 32u && pbits != 64u) {
            return;
        }
        for (unsigned i = 1u; i < k; ++i) {
            if (nir_intrinsic_matrix_layout(m[i]) != layout || nir_intrinsic_base(m[i]) != base_imm ||
                m[i]->src[1].ssa != uaddr || m[i]->src[0].ssa->bit_size != pbits) {
                return;
            }
        }
        nir_intrinsic_instr *first = m[0];
        nir_intrinsic_instr *last = m[0];
        for (unsigned i = 1u; i < k; ++i) {
            if (m[i]->instr.index < first->instr.index) {
                first = m[i];
            }
            if (m[i]->instr.index > last->instr.index) {
                last = m[i];
            }
        }
        for (nir_instr *cur = nir_instr_next(&first->instr); cur && cur != &last->instr; cur = nir_instr_next(cur)) {
            if (!safe_between_ldsm(cur)) {
                return;
            }
        }
        for (unsigned i = 0u; i < k; ++i) {
            bool early_use = false;
            nir_foreach_use(u, &m[i]->def) {
                if (!nir_src_is_if(u)) {
                    nir_instr *ui = nir_src_use_instr(u);
                    if (ui->block == block && ui->index <= last->instr.index && !erased.count(ui)) {
                        early_use = true;
                        break;
                    }
                }
            }
            if (early_use) {
                return;
            }
        }

        const uint64_t mask_bits = (pbits == 32u) ? 0xffffffffull : 0xffffffffffffffffull;
        std::vector<std::pair<nir_def *, uint64_t>> lterms[4];
        uint64_t offs[4] {};
        for (unsigned i = 0u; i < k; ++i) {
            canon_terms(m[i]->src[0].ssa, pbits, mask_bits, lterms[i], offs[i]);
        }
        const bool same_base = (k == 2u) ? (lterms[0] == lterms[1])
                                         : (lterms[0] == lterms[1] && lterms[0] == lterms[2] && lterms[0] == lterms[3]);
        const bool paired_row_base =
            (k == 4u && lterms[0] == lterms[2] && lterms[1] == lterms[3] &&
             ((offs[2] - offs[0]) & mask_bits) == ((offs[3] - offs[1]) & mask_bits));
        auto diff_signed = [&](unsigned i) -> int64_t {
            const uint64_t d = (offs[i] - offs[0]) & mask_bits;
            return (pbits == 32u) ? static_cast<int64_t>(static_cast<int32_t>(d)) : static_cast<int64_t>(d);
        };
        const bool grid_2d =
            (k == 4u && same_base &&
             ((offs[3] - offs[0]) & mask_bits) == (((offs[1] - offs[0]) + (offs[2] - offs[0])) & mask_bits));
        if (k == 4u && !grid_2d && !paired_row_base) {
            return;
        }
        if (k == 2u && !same_base) {
            // Avoid extra per-load bcsel register pressure when the two addresses do not share a base.
            return;
        }

        // Keep constant offs[0] outside the canonicalized lane-selected base so CSE shares one
        // base GPR across all K-slices (e.g. [rB + 0x0], [rB + 0x10], [rB + 0x500], ...).
        b.cursor = nir_after_instr(&last->instr);
        nir_def *lane = nir_load_subgroup_invocation(&b);
        nir_def *shared = nullptr;
        if (k == 2u) {
            shared = emit_terms(b, pbits, lterms[0]);
            if (nir_def *t1 = make_lane_bit_term(b, lane, 3u, diff_signed(1u), pbits)) {
                shared = nir_iadd(&b, shared, t1);
            }
        } else if (grid_2d) {
            shared = emit_terms(b, pbits, lterms[0]);
            if (nir_def *t1 = make_lane_bit_term(b, lane, 3u, diff_signed(1u), pbits)) {
                shared = nir_iadd(&b, shared, t1);
            }
            if (nir_def *t2 = make_lane_bit_term(b, lane, 4u, diff_signed(2u), pbits)) {
                shared = nir_iadd(&b, shared, t2);
            }
        } else {
            nir_def *rb0 = emit_terms(b, pbits, lterms[0]);
            nir_def *rb1 = emit_terms(b, pbits, lterms[1]);
            const int64_t row_off_diff = diff_signed(1u);
            if (row_off_diff != 0) {
                rb1 = nir_iadd_imm(&b, rb1, row_off_diff);
            }
            nir_def *sel_row = nir_ine_imm(&b, nir_iand_imm(&b, lane, 8), 0);
            shared = nir_bcsel(&b, sel_row, rb1, rb0);
            if (nir_def *t2 = make_lane_bit_term(b, lane, 4u, diff_signed(2u), pbits)) {
                shared = nir_iadd(&b, shared, t2);
            }
        }
        nir_def *addr = (offs[0] != 0u) ? nir_iadd_imm(&b, shared, static_cast<int64_t>(offs[0])) : shared;

        nir_intrinsic_instr *comb = nir_intrinsic_instr_create(nir, nir_intrinsic_cmat_load_shared_nv);
        comb->num_components = static_cast<uint8_t>(2u * k);
        comb->src[0] = nir_src_for_ssa(addr);
        comb->src[1] = nir_src_for_ssa(uaddr);
        nir_intrinsic_set_num_matrices(comb, k);
        nir_intrinsic_set_matrix_layout(comb, layout);
        nir_intrinsic_set_base(comb, base_imm);
        nir_def_init(&comb->instr, &comb->def, 2u * k, 16u);
        nir_builder_instr_insert(&b, &comb->instr);
        comb->instr.index = last->instr.index;
        for (unsigned i = 0u; i < k; ++i) {
            nir_def *slice = nir_channels(&b, &comb->def, 0x3u << (2u * i));
            nir_def_instr(slice)->index = last->instr.index;
            nir_def_replace(&m[i]->def, slice);
            erased.insert(&m[i]->instr);
        }
        eliminated += (k - 1u);
    };

    for (nir_intrinsic_instr *mma : mmas) {
        try_coalesce_src(mma->instr.block, mma->src[0].ssa);
        try_coalesce_src(mma->instr.block, mma->src[1].ssa);
    }
    nir_progress(eliminated > 0u, impl, nir_metadata_control_flow);
    if (eliminated > 0u) {
        nir_opt_copy_prop(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
    return eliminated;
}

// Guard Clang-inlined normalize(v) / fast::normalize(v) patterns:
//   fmul(v, splat(frsq(fdot(v, v)))) -> (len2 > 0) ? fmul(v, frsq(bcsel(len2 > 0, len2, 1))) : 0
// Prevents (0, 0) * +Inf = (NaN, NaN) in flat SDF interiors (e.g. QuartzCore sdf_gen_gradients_lpf).
bool nvair_guard_zero_normalize(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }
    nir_builder b = nir_builder_create(impl);
    bool progress = false;
    nir_foreach_block(block, impl) {
        nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu) {
                continue;
            }
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fmul) {
                continue;
            }
            const unsigned comps = alu->def.num_components;
            const unsigned bs = alu->def.bit_size;
            if ((bs != 16u && bs != 32u) || comps < 1u || comps > 4u) {
                continue;
            }
            int rsq_idx = -1;
            nir_alu_instr *rsq_alu = nullptr;
            nir_alu_instr *dot_alu = nullptr;
            for (int side = 0; side < 2; ++side) {
                nir_alu_instr *cand_rsq = nir_def_as_alu_or_null(alu->src[side].src.ssa);
                if (!cand_rsq) {
                    continue;
                }
                const uint8_t rsq_ch = alu->src[side].swizzle[0];
                bool same_rsq_ch = true;
                for (unsigned c = 1u; c < comps; ++c) {
                    if (alu->src[side].swizzle[c] != rsq_ch) {
                        same_rsq_ch = false;
                        break;
                    }
                }
                if (!same_rsq_ch) {
                    continue;
                }
                // Unwrap f2f16(frsq(f2f32(fdot))) emitted by f16 rsqrt lowering.
                if (bs == 16u && cand_rsq->op == nir_op_f2f16) {
                    cand_rsq = nir_def_as_alu_or_null(cand_rsq->src[0].src.ssa);
                }
                if (!cand_rsq || cand_rsq->op != nir_op_frsq) {
                    continue;
                }
                nir_alu_instr *cand_dot = nir_def_as_alu_or_null(cand_rsq->src[0].src.ssa);
                if (cand_dot && bs == 16u && cand_dot->op == nir_op_f2f32) {
                    cand_dot = nir_def_as_alu_or_null(cand_dot->src[0].src.ssa);
                }
                if (!cand_dot || cand_dot->def.bit_size != bs) {
                    continue;
                }
                unsigned dot_n = 0u;
                switch (cand_dot->op) {
                    case nir_op_fdot2:
                    case nir_op_fdot2_replicated:
                        dot_n = 2u;
                        break;
                    case nir_op_fdot3:
                    case nir_op_fdot3_replicated:
                        dot_n = 3u;
                        break;
                    case nir_op_fdot4:
                    case nir_op_fdot4_replicated:
                        dot_n = 4u;
                        break;
                    default:
                        break;
                }
                if (dot_n == 0u) {
                    continue;
                }
                nir_def *dv = cand_dot->src[0].src.ssa;
                if (cand_dot->src[1].src.ssa != dv) {
                    continue;
                }
                bool dot_self = true;
                for (unsigned c = 0u; c < dot_n; ++c) {
                    if (cand_dot->src[0].swizzle[c] != cand_dot->src[1].swizzle[c]) {
                        dot_self = false;
                        break;
                    }
                }
                if (!dot_self) {
                    continue;
                }
                const nir_alu_src &v_src = alu->src[1 - side];
                if (v_src.src.ssa != dv) {
                    continue;
                }
                bool v_matches = true;
                if (comps == dot_n) {
                    for (unsigned c = 0u; c < comps; ++c) {
                        if (v_src.swizzle[c] != cand_dot->src[0].swizzle[c]) {
                            v_matches = false;
                            break;
                        }
                    }
                } else if (comps == 1u) {
                    v_matches = false;
                    for (unsigned c = 0u; c < dot_n; ++c) {
                        if (v_src.swizzle[0] == cand_dot->src[0].swizzle[c]) {
                            v_matches = true;
                            break;
                        }
                    }
                } else {
                    v_matches = false;
                }
                if (!v_matches) {
                    continue;
                }
                rsq_idx = side;
                rsq_alu = cand_rsq;
                dot_alu = cand_dot;
                break;
            }
            if (rsq_idx < 0 || !rsq_alu || !dot_alu) {
                continue;
            }

            b.cursor = nir_before_instr(&alu->instr);
            b.fp_math_ctrl = nir_fp_fast_math | nir_fp_preserve_nan;
            const nir_alu_src &v_src = alu->src[1 - rsq_idx];
            nir_def *v_val = nir_mov_alu(&b, v_src, comps);
            nir_def *vf = (bs == 16u) ? nir_f2f32(&b, v_val) : v_val;
            const unsigned wbs = vf->bit_size;
            nir_def *len2 = nullptr;
            if (bs == 16u) {
                // Recompute dot in f32 so small half vectors never underflow len2 to 0.0h.
                nir_def *dv_full = nir_mov_alu(&b, dot_alu->src[0],
                    (dot_alu->op == nir_op_fdot2 || dot_alu->op == nir_op_fdot2_replicated) ? 2u :
                    ((dot_alu->op == nir_op_fdot3 || dot_alu->op == nir_op_fdot3_replicated) ? 3u : 4u));
                nir_def *dv32 = nir_f2f32(&b, dv_full);
                len2 = nir_fdot(&b, dv32, dv32);
            } else {
                const uint8_t len2_ch = rsq_alu->src[0].swizzle[alu->src[rsq_idx].swizzle[0]];
                len2 = nir_channel(&b, rsq_alu->src[0].src.ssa, len2_ch);
            }
            nir_def *zero_s = nir_imm_floatN_t(&b, 0.0, wbs);
            nir_def *one_s = nir_imm_floatN_t(&b, 1.0, wbs);
            nir_def *pos = nir_flt(&b, zero_s, len2);
            nir_def *safe_len2 = nir_bcsel(&b, pos, len2, one_s);
            nir_def *safe_rsq = nir_frsq(&b, safe_len2);
            nir_def *norm = nir_fmul(&b, vf, safe_rsq);
            nir_def *zero_v = nir_replicate(&b, zero_s, comps);
            nir_def *out = nir_bcsel(&b, pos, norm, zero_v);
            if (bs == 16u) {
                out = nir_f2f16(&b, out);
            }
            nir_def_replace(&alu->def, out);
            progress = true;
        }
    }
    if (progress) {
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
    return progress;
}

static bool is_sfu_alu_op(nir_op op) {
    switch (op) {
        case nir_op_fsqrt:
        case nir_op_frsq:
        case nir_op_frcp:
        case nir_op_flog2:
        case nir_op_fexp2:
        case nir_op_fsin:
        case nir_op_fcos:
            return true;
        default:
            return false;
    }
}

static bool match_splat_u32_const(nir_def *def, uint32_t expected, unsigned comps) {
    if (!def || def->bit_size != 32u || def->num_components != comps) {
        return false;
    }
    if (nir_def_instr(def)->type != nir_instr_type_load_const) {
        return false;
    }
    nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(def));
    for (unsigned c = 0u; c < comps; ++c) {
        if (lc->value[c].u32 != expected) {
            return false;
        }
    }
    return true;
}

static bool match_scalar_u32_const(const nir_alu_src &src, uint32_t expected) {
    nir_def *def = src.src.ssa;
    if (!def || def->bit_size != 32u || nir_def_instr(def)->type != nir_instr_type_load_const) {
        return false;
    }
    nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(def));
    return lc->value[src.swizzle[0]].u32 == expected;
}

static bool match_fdot_self(nir_alu_instr *dot, nir_def **out_vec, unsigned *out_comps) {
    if (!dot || dot->def.bit_size != 32u) {
        return false;
    }
    unsigned n = 0u;
    switch (dot->op) {
        case nir_op_fdot2:
        case nir_op_fdot2_replicated:
            n = 2u;
            break;
        case nir_op_fdot3:
        case nir_op_fdot3_replicated:
            n = 3u;
            break;
        case nir_op_fdot4:
        case nir_op_fdot4_replicated:
            n = 4u;
            break;
        default:
            return false;
    }
    nir_def *v = dot->src[0].src.ssa;
    if (!v || dot->src[1].src.ssa != v || v->bit_size != 32u || v->num_components != n) {
        return false;
    }
    for (unsigned c = 0u; c < n; ++c) {
        if (dot->src[0].swizzle[c] != c || dot->src[1].swizzle[c] != c) {
            return false;
        }
    }
    *out_vec = v;
    *out_comps = n;
    return true;
}

static bool block_only_pure_alu_const(nir_block *blk, nir_def *allowed_external_def) {
    nir_foreach_instr(ins, blk) {
        if (ins->type != nir_instr_type_alu && ins->type != nir_instr_type_load_const) {
            return false;
        }
        nir_def *d = nir_instr_def(ins);
        if (d && d != allowed_external_def) {
            nir_foreach_use_including_if(u, d) {
                if (nir_src_is_if(u) || nir_src_use_instr(u)->block != blk) {
                    return false;
                }
            }
        }
    }
    return true;
}

static bool match_scaled_length_block(nir_block *blk,
                                      nir_def *out_val,
                                      uint32_t scale_bits,
                                      uint32_t inv_bits,
                                      nir_def **out_vec,
                                      unsigned *out_comps) {
    if (!blk || !out_val || nir_def_instr(out_val)->block != blk) {
        return false;
    }
    nir_alu_instr *mul_inv = nir_def_as_alu_or_null(out_val);
    if (!mul_inv || mul_inv->op != nir_op_fmul || mul_inv->def.num_components != 1u || mul_inv->def.bit_size != 32u) {
        return false;
    }
    nir_def *sqrt_def = nullptr;
    if (match_scalar_u32_const(mul_inv->src[1], inv_bits)) {
        sqrt_def = mul_inv->src[0].src.ssa;
    } else if (match_scalar_u32_const(mul_inv->src[0], inv_bits)) {
        sqrt_def = mul_inv->src[1].src.ssa;
    } else {
        return false;
    }
    nir_alu_instr *sq = nir_def_as_alu_or_null(sqrt_def);
    if (!sq || sq->op != nir_op_fsqrt || sq->instr.block != blk) {
        return false;
    }
    nir_alu_instr *dot = nir_def_as_alu_or_null(sq->src[0].src.ssa);
    if (!dot || dot->instr.block != blk) {
        return false;
    }
    nir_def *scaled = nullptr;
    unsigned comps = 0u;
    if (!match_fdot_self(dot, &scaled, &comps)) {
        return false;
    }
    nir_alu_instr *mul_sc = nir_def_as_alu_or_null(scaled);
    if (!mul_sc || mul_sc->op != nir_op_fmul || mul_sc->instr.block != blk) {
        return false;
    }
    nir_def *vec = nullptr;
    if (match_splat_u32_const(mul_sc->src[1].src.ssa, scale_bits, comps)) {
        vec = mul_sc->src[0].src.ssa;
    } else if (match_splat_u32_const(mul_sc->src[0].src.ssa, scale_bits, comps)) {
        vec = mul_sc->src[1].src.ssa;
    } else {
        return false;
    }
    if (!vec || vec->bit_size != 32u || vec->num_components != comps) {
        return false;
    }
    for (unsigned c = 0u; c < comps; ++c) {
        const nir_alu_src &vs = (vec == mul_sc->src[0].src.ssa) ? mul_sc->src[0] : mul_sc->src[1];
        if (vs.swizzle[c] != c) {
            return false;
        }
    }
    if (!block_only_pure_alu_const(blk, out_val)) {
        return false;
    }
    *out_vec = vec;
    *out_comps = comps;
    return true;
}

// Collapse Metal Clang -fno-fast-math length(v) 3-way overflow/underflow diamonds into a single
// hot-path fsqrt(dot) + one cold dont_flatten rescale branch (100% IEEE-754 bit-exact), and mark
// expensive SFU branches dont_flatten so peephole_select never speculates redundant MUFU.SQRTs.
bool nvair_opt_safe_length_and_sfu_if(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }
    struct SafeLenMatch {
        nir_if *outer_if;
        nir_phi_instr *outer_phi;
        nir_def *dot_def;
        nir_def *vec_def;
        unsigned comps;
    };
    std::vector<SafeLenMatch> matches;

    std::function<void(struct exec_list *)> collect = [&](struct exec_list *cf_list) {
        foreach_list_typed(nir_cf_node, node, node, cf_list) {
            if (node->type == nir_cf_node_loop) {
                collect(&nir_cf_node_as_loop(node)->body);
                continue;
            }
            if (node->type != nir_cf_node_if) {
                continue;
            }
            nir_if *outer = nir_cf_node_as_if(node);
            bool matched = false;

            // Match: outer_cond = ieq(iand(d, 0x7fffffff), 0x7f800000)
            nir_alu_instr *cmp_inf = outer->condition.ssa ? nir_def_as_alu_or_null(outer->condition.ssa) : nullptr;
            nir_def *dot_def = nullptr;
            if (cmp_inf && cmp_inf->op == nir_op_ieq) {
                nir_def *and_def = nullptr;
                if (match_scalar_u32_const(cmp_inf->src[1], 0x7f800000u)) {
                    and_def = cmp_inf->src[0].src.ssa;
                } else if (match_scalar_u32_const(cmp_inf->src[0], 0x7f800000u)) {
                    and_def = cmp_inf->src[1].src.ssa;
                }
                nir_alu_instr *iand_alu = and_def ? nir_def_as_alu_or_null(and_def) : nullptr;
                if (iand_alu && iand_alu->op == nir_op_iand) {
                    if (match_scalar_u32_const(iand_alu->src[1], 0x7fffffffu)) {
                        dot_def = iand_alu->src[0].src.ssa;
                    } else if (match_scalar_u32_const(iand_alu->src[0], 0x7fffffffu)) {
                        dot_def = iand_alu->src[1].src.ssa;
                    }
                }
            }

            if (dot_def && dot_def->bit_size == 32u && dot_def->num_components == 1u &&
                nir_if_first_then_block(outer) == nir_if_last_then_block(outer)) {
                nir_block *b_inf = nir_if_first_then_block(outer);
                nir_cf_node *e0 = &nir_if_first_else_block(outer)->cf_node;
                nir_cf_node *e1 = e0 ? nir_cf_node_next(e0) : nullptr;
                nir_cf_node *e2 = e1 ? nir_cf_node_next(e1) : nullptr;
                nir_cf_node *e3 = e2 ? nir_cf_node_next(e2) : nullptr;
                nir_cf_node *after_outer = nir_cf_node_next(&outer->cf_node);
                if (e0 && e1 && e2 && !e3 &&
                    e0->type == nir_cf_node_block &&
                    e1->type == nir_cf_node_if &&
                    e2->type == nir_cf_node_block &&
                    after_outer && after_outer->type == nir_cf_node_block) {
                    nir_block *b_chk = nir_cf_node_as_block(e0);
                    nir_if *inner = nir_cf_node_as_if(e1);
                    nir_block *b_ijoin = nir_cf_node_as_block(e2);
                    nir_block *b_ojoin = nir_cf_node_as_block(after_outer);

                    nir_phi_instr *outer_phi = nir_first_phi_in_block(b_ojoin);
                    nir_phi_instr *inner_phi = nir_first_phi_in_block(b_ijoin);
                    nir_alu_instr *cmp_sub =
                        inner->condition.ssa ? nir_def_as_alu_or_null(inner->condition.ssa) : nullptr;

                    if (outer_phi && !nir_next_phi(outer_phi) &&
                        outer_phi->def.bit_size == 32u && outer_phi->def.num_components == 1u &&
                        inner_phi && !nir_next_phi(inner_phi) &&
                        inner_phi->def.bit_size == 32u && inner_phi->def.num_components == 1u &&
                        cmp_sub && cmp_sub->op == nir_op_flt &&
                        cmp_sub->src[0].src.ssa == dot_def &&
                        match_scalar_u32_const(cmp_sub->src[1], 0x0c000000u) &&
                        nir_if_first_then_block(inner) == nir_if_last_then_block(inner) &&
                        nir_if_first_else_block(inner) == nir_if_last_else_block(inner) &&
                        nir_block_last_instr(b_ijoin) == &inner_phi->instr) {
                        nir_block *b_sub = nir_if_first_then_block(inner);
                        nir_block *b_norm = nir_if_first_else_block(inner);
                        nir_phi_src *o_then = nir_phi_get_src_from_block(outer_phi, b_inf);
                        nir_phi_src *o_else = nir_phi_get_src_from_block(outer_phi, b_ijoin);
                        nir_phi_src *i_then = nir_phi_get_src_from_block(inner_phi, b_sub);
                        nir_phi_src *i_else = nir_phi_get_src_from_block(inner_phi, b_norm);

                        // Ensure inner_phi is only used by outer_phi.
                        bool inner_phi_single = (o_else && o_else->src.ssa == &inner_phi->def);
                        if (inner_phi_single) {
                            nir_foreach_use_including_if(u, &inner_phi->def) {
                                if (u != &o_else->src) {
                                    inner_phi_single = false;
                                    break;
                                }
                            }
                        }
                        // Ensure b_chk only feeds inner->condition.
                        bool chk_clean = true;
                        nir_foreach_instr(ins, b_chk) {
                            if (ins->type != nir_instr_type_alu && ins->type != nir_instr_type_load_const) {
                                chk_clean = false;
                                break;
                            }
                            nir_def *d = nir_instr_def(ins);
                            if (d && d != inner->condition.ssa) {
                                nir_foreach_use_including_if(u, d) {
                                    if (nir_src_is_if(u) || nir_src_use_instr(u)->block != b_chk) {
                                        chk_clean = false;
                                        break;
                                    }
                                }
                            }
                        }

                        nir_def *v_inf = nullptr, *v_sub = nullptr;
                        unsigned c_inf = 0u, c_sub = 0u;
                        nir_alu_instr *norm_sq = i_else ? nir_def_as_alu_or_null(i_else->src.ssa) : nullptr;
                        if (inner_phi_single && chk_clean && o_then && i_then && i_else &&
                            norm_sq && norm_sq->op == nir_op_fsqrt &&
                            norm_sq->src[0].src.ssa == dot_def &&
                            block_only_pure_alu_const(b_norm, &norm_sq->def) &&
                            match_scaled_length_block(b_inf, o_then->src.ssa, 0x1e800000u, 0x60800000u, &v_inf, &c_inf) &&
                            match_scaled_length_block(b_sub, i_then->src.ssa, 0x5f800000u, 0x1f800000u, &v_sub, &c_sub) &&
                            v_inf == v_sub && c_inf == c_sub) {
                            matches.push_back({outer, outer_phi, dot_def, v_inf, c_inf});
                            matched = true;
                        }
                    }
                }
            }

            if (!matched) {
                collect(&outer->then_list);
                collect(&outer->else_list);
            }
        }
    };
    collect(&impl->body);

    bool progress = false;
    nir_builder b = nir_builder_create(impl);
    const bool frag_fast_len = (nir->info.stage == MESA_SHADER_FRAGMENT);
    for (const auto &m : matches) {
        b.cursor = nir_before_cf_node(&m.outer_if->cf_node);
        if (frag_fast_len) {
            // Fragment shaders under -fno-fast-math (ANGLE WebGL / Apple OpenGL) emit a 3-way
            // overflow/underflow diamond for length(v) that injects BSSY/BSYNC yield stalls and
            // blocks 1/length(v)->rsq(dot) & pow(length(v),8)->dot^4 folding. Direct fsqrt(dot)
            // is exact for 0 and all normal values while enabling full algebraic fusion.
            b.fp_math_ctrl = nir_fp_fast_math;
            nir_def *res = nir_fsqrt(&b, m.dot_def);
            nir_def_replace(&m.outer_phi->def, res);
            nir_cf_node_remove(&m.outer_if->cf_node);
            progress = true;
            continue;
        }
        b.fp_math_ctrl = nir_fp_preserve_nan | nir_fp_preserve_inf | nir_fp_preserve_signed_zero |
                         nir_fp_no_reassoc | nir_fp_no_transform;
        nir_def *r_fast = nir_fsqrt(&b, m.dot_def);
        nir_def *u_abs = nir_iand_imm(&b, m.dot_def, 0x7fffffffu);
        nir_def *rare = nir_uge_imm(&b, nir_iadd_imm(&b, u_abs, 0xf4000000u), 0x7f800000u - 0x0c000000u);
        nir_if *nif = nir_push_if(&b, rare);
        nif->control = nir_selection_control_dont_flatten;
        nir_def *is_inf = nir_ieq_imm(&b, u_abs, 0x7f800000u);
        nir_def *scale_s = nir_bcsel(&b, is_inf, nir_imm_int(&b, 0x1e800000), nir_imm_int(&b, 0x5f800000));
        nir_def *inv_s = nir_bcsel(&b, is_inf, nir_imm_int(&b, 0x60800000), nir_imm_int(&b, 0x1f800000));
        nir_def *scaled = nir_fmul(&b, m.vec_def, nir_replicate(&b, scale_s, m.comps));
        nir_def *sd = nir_fdot(&b, scaled, scaled);
        nir_def *r_rare = nir_fmul(&b, nir_fsqrt(&b, sd), inv_s);
        nir_pop_if(&b, nif);
        nir_def *res = nir_if_phi(&b, r_rare, r_fast);
        nir_def_replace(&m.outer_phi->def, res);
        nir_cf_node_remove(&m.outer_if->cf_node);
        progress = true;
    }

    // Prevent peephole_select from speculating expensive SFU ops across non-trivial branches.
    std::function<void(struct exec_list *)> guard_sfu = [&](struct exec_list *cf_list) {
        foreach_list_typed(nir_cf_node, node, node, cf_list) {
            if (node->type == nir_cf_node_loop) {
                guard_sfu(&nir_cf_node_as_loop(node)->body);
                continue;
            }
            if (node->type != nir_cf_node_if) {
                continue;
            }
            nir_if *nif = nir_cf_node_as_if(node);
            if (nif->control == nir_selection_control_none &&
                nir_if_first_then_block(nif) == nir_if_last_then_block(nif) &&
                nir_if_first_else_block(nif) == nir_if_last_else_block(nif)) {
                auto count_side = [](nir_block *blk, unsigned &alu_cnt, unsigned &sfu_cnt) {
                    alu_cnt = 0u;
                    sfu_cnt = 0u;
                    nir_foreach_instr(ins, blk) {
                        if (ins->type == nir_instr_type_alu) {
                            alu_cnt++;
                            if (is_sfu_alu_op(nir_instr_as_alu(ins)->op)) {
                                sfu_cnt++;
                            }
                        }
                    }
                };
                unsigned t_alu = 0u, t_sfu = 0u, e_alu = 0u, e_sfu = 0u;
                count_side(nir_if_first_then_block(nif), t_alu, t_sfu);
                count_side(nir_if_first_else_block(nif), e_alu, e_sfu);
                const bool both_sfu = (t_sfu > 0u && e_sfu > 0u);
                const bool frag_heavy_sfu = (nir->info.stage == MESA_SHADER_FRAGMENT &&
                                             (t_sfu + e_sfu > 0u) &&
                                             std::max(t_alu, e_alu) >= 5u);
                if (both_sfu || frag_heavy_sfu) {
                    nif->control = nir_selection_control_dont_flatten;
                    progress = true;
                }
            }
            guard_sfu(&nif->then_list);
            guard_sfu(&nif->else_list);
        }
    };
    guard_sfu(&impl->body);

    if (nir_progress(progress, impl, nir_metadata_none)) {
        nir_opt_dce(nir);
    }
    return progress;
}

}
