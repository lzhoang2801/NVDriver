//
// nvair_nir_opts.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_nir_bridge.hpp"

#include <algorithm>
#include <bit>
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
#include "compiler/nir/nir_control_flow.h"
#include "nouveau/compiler/nak_private.h"

namespace nvair {

bool nvair_can_bound_shared(nir_shader *shader) {
    if (!shader->info.shared_size)
        return false;
    // Sign extension can raise the unsigned value above the bound NIR carries through an arithmetic shift.
    nir_foreach_function_impl(impl, shader) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == nir_op_ishr)
                    return false;
            }
        }
    }
    return true;
}

void nvair_guard_shared(nir_shader *shader) {
    const bool useBounds = nvair_can_bound_shared(shader);
    auto *impl = nir_shader_get_entrypoint(shader);
    struct Check {
        nir_intrinsic_instr *op;
        uint32_t first;
        uint32_t count;
    };
    std::vector<Check> pending;
    struct hash_table ranges;
    _mesa_pointer_hash_table_init(&ranges, nullptr);
    nir_foreach_block(block, impl) {
        nir_foreach_instr(ins, block) {
            if (ins->type != nir_instr_type_intrinsic)
                continue;
            auto *op = nir_instr_as_intrinsic(ins);
            if (!is_shared_access(op->intrinsic))
                continue;
            const bool store = op->intrinsic == nir_intrinsic_store_shared;
            const auto access = nir_intrinsic_access(op);
            if (access & ACCESS_IN_BOUNDS) {
                nir_intrinsic_set_access(op, static_cast<gl_access_qualifier>(access & ~ACCESS_IN_BOUNDS));
                continue;
            }
            const auto &addr = op->src[store ? 1 : 0];
            auto *data = store ? op->src[0].ssa : &op->def;
            const int64_t base = nir_intrinsic_base(op);
            const unsigned components = store ? std::bit_width(nir_intrinsic_write_mask(op)) : data->num_components;
            const int64_t bytes = components * data->bit_size / 8u;
            const int64_t last = shader->info.shared_size - base - bytes;
            const int64_t first = std::max<int64_t>(0, -base);
            if (nir_src_is_const(addr)) {
                const int64_t offset = nir_src_as_uint(addr);
                if (offset < first || offset > last)
                    pending.push_back({op, 0, 0});
            } else if (first ||
                       last < 0 ||
                       !useBounds ||
                       nir_unsigned_upper_bound(shader, &ranges, nir_get_scalar(addr.ssa, 0)) > last) {
                pending.push_back(
                    {op, static_cast<uint32_t>(first), static_cast<uint32_t>(std::max<int64_t>(0, last - first + 1))});
            }
        }
    }
    _mesa_hash_table_fini(&ranges, nullptr);
    if (pending.empty())
        return;
    nir_builder b = nir_builder_create(impl);
    for (auto [op, first, count] : pending) {
        const bool store = op->intrinsic == nir_intrinsic_store_shared;
        auto *addr = op->src[store ? 1 : 0].ssa;
        auto *data = store ? op->src[0].ssa : &op->def;
        b.cursor = nir_before_instr(&op->instr);
        if (!count) {
            if (!store)
                nir_def_rewrite_uses(data, nir_imm_zero(&b, data->num_components, data->bit_size));
            nir_instr_remove(&op->instr);
            continue;
        }
        auto *guard = nir_push_if(&b, nir_ult_imm(&b, nir_iadd_imm(&b, addr, -int64_t {first}), count));
        nir_instr_move(b.cursor, &op->instr);
        nir_def *zero = nullptr;
        if (!store) {
            nir_push_else(&b, guard);
            zero = nir_imm_zero(&b, data->num_components, data->bit_size);
        }
        nir_pop_if(&b, guard);
        if (!store) {
            nir_def *phi = nir_if_phi(&b, data, zero);
            nir_foreach_use_including_if_safe(use, data) {
                if (nir_src_is_if(use) || nir_src_use_instr(use) != nir_def_instr(phi))
                    nir_src_rewrite(use, phi);
            }
        }
    }
    nir_progress(true, impl, nir_metadata_none);
}

static bool trace_scratch_addr(nir_def *addr, const ScratchLayoutInfo &layout, std::vector<bool> &out) {
    std::vector<nir_def *> pending {addr};
    std::unordered_set<nir_def *> seen;
    bool found = false;
    while (!pending.empty()) {
        auto *d = pending.back();
        pending.pop_back();
        if (!d || d->num_components != 1u || d->bit_size < 32u)
            return false;
        if (!seen.insert(d).second)
            continue;

        if (nir_def_is_const(d)) {
            const uint64_t off = nir_src_as_uint(nir_src_for_ssa(d));
            auto it = std::find_if(layout.regions.begin(), layout.regions.end(), [&](const auto &region) {
                return region.ever_dynamic && off >= region.start && off < region.end;
            });
            if (it == layout.regions.end())
                return false;
            out[it - layout.regions.begin()] = true;
            found = true;
        } else if (auto *phi = nir_def_as_phi_or_null(d)) {
            nir_foreach_phi_src(src, phi) { pending.push_back(src->src.ssa); }
        } else if (auto *alu = nir_def_as_alu_or_null(d)) {
            switch (alu->op) {
            case nir_op_mov:
            case nir_op_u2u32:
            case nir_op_i2i32:
            case nir_op_u2u64:
            case nir_op_i2i64:
                pending.push_back(alu->src[0].src.ssa);
                break;
            case nir_op_bcsel:
                pending.push_back(alu->src[1].src.ssa);
                pending.push_back(alu->src[2].src.ssa);
                break;
            default:
                // A negative index can reach an earlier allocation than the constant in a sum.
                return false;
            }
        } else {
            return false;
        }
    }
    return found;
}

// Forward intra-block constant-offset scratch stores and promote non-aliased constant
// scratch slots to function_temp variables in a fixed-point loop so NIR lowers them to SSA.
// Separating dynamic stores from dynamic loads allows constant-stored scratch pointers
// (e.g. stack-allocated pointer tables) to fold into constant offsets and eliminate SLM.
static bool nvair_opt_promote_scratch_once(nir_shader *nir,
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
            for (nir_def *da : dyn_addrs) {
                if (trace_scratch_addr(da, *layout, region_tainted))
                    continue;
                for (size_t r = 0; r < nreg; ++r)
                    region_tainted[r] = layout->regions[r].ever_dynamic;
                return;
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

    auto overlaps_tainted = [&](const std::vector<bool> &tainted, uint32_t off, uint32_t bytes) {
        for (size_t r = 0; r < tainted.size(); ++r) {
            if (tainted[r] && off < layout->regions[r].end && off + bytes > layout->regions[r].start)
                return true;
        }
        return false;
    };
    auto overlaps_load_tainted = [&](uint32_t off, uint32_t bytes) {
        return load_all_tainted || overlaps_tainted(load_tainted, off, bytes);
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
        const bool ok = !a.partial && !overlaps_tainted(store_tainted, a.off, a.bytes);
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
                overlaps_tainted(store_tainted, wc.w_start, wc.w_end - wc.w_start)) {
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
                    if ((a.bits != 8u && a.bits != 16u && a.bits != 32u && a.bits != 64u) ||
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
            } else {
                nir_def *lv = nir_load_var(&b, vit->second);
                nir_def_replace(&a.intrin->def, lv);
                any_progress = true;
                continue;
            }
        } else if (const WordCluster *wc = find_valid_cluster(a.off, a.bytes)) {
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
                            nir_def *ins = nir_ishl_imm(&b, nir_u2u32(&b, ev), sh);
                            nir_store_var(&b, word_vars[woff], nir_ior(&b, nir_iand_imm(&b, oldw, mask), ins), 1u);
                        }
                    }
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
                        elems[c] = nir_u2u8(&b, nir_ushr_imm(&b, w, sh));
                    }
                }
                nir_def *res = (a.comps == 1u) ? elems[0] : nir_vec(&b, elems, a.comps);
                nir_def_replace(&a.intrin->def, res);
                any_progress = true;
                continue;
            }
        } else {
            all_removed = false;
            remaining_max_end = std::max(remaining_max_end, a.off + a.bytes);
            continue;
        }
        if (!overlaps_load_tainted(a.off, a.bytes)) {
            nir_instr_remove(&a.intrin->instr);
            any_progress = true;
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
static bool nvair_opt_compact_scratch(nir_shader *nir, nvair::ScratchLayoutInfo *layout) {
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
            const nir_src &off_src = *nir_get_io_offset_src(intrin);
            if (nir_src_is_const(off_src)) {
                const bool is_store = intrin->intrinsic == nir_intrinsic_store_scratch;
                const uint32_t off = static_cast<uint32_t>(nir_src_as_uint(off_src));
                const unsigned bits = is_store ? intrin->src[0].ssa->bit_size : intrin->def.bit_size;
                const unsigned comps = is_store ? intrin->src[0].ssa->num_components : intrin->def.num_components;
                const uint32_t bytes = comps * std::max<uint32_t>(1u, bits / 8u);
                min_live_off = std::min(min_live_off, off);
                max_live_end = std::max(max_live_end, off + bytes);
            } else if (!trace_scratch_addr(off_src.ssa, *layout, live_regions)) {
                return false;
            }
        }
    }

    if (ops.empty()) {
        nir->scratch_size = 0u;
        return true;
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
        nir_src &off_src = *nir_get_io_offset_src(intrin);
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

static nir_def *operandWithImmediate(nir_def *def, nir_op op, uint32_t immediate) {
    nir_alu_instr *alu = nir_def_as_alu_or_null(def);
    if (!alu || alu->op != op || def->num_components != 1u || def->bit_size != 32u) {
        return nullptr;
    }
    for (unsigned i = 0u; i < (op == nir_op_iadd ? 2u : 1u); ++i) {
        const auto &src = alu->src[1u - i];
        const nir_src other = alu->src[i].src;
        if (other.ssa->num_components == 1u && nir_src_is_const(src.src) && nir_alu_src_as_uint(src) == immediate) {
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

// Warp-interleaved scratch can use shared memory only when the shader leaves it unused.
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
    // Target >= 8 resident warps/SM across Turing..Blackwell and stay within NAK's u16 shared_size limit.
    const uint32_t sm_max_smem = 1024u * dev.sm_smem_sizes_kB[dev.sm_smem_size_count - 1u];
    const uint32_t max_frame_bytes = std::min<uint32_t>(1024u, ((sm_max_smem / 8u) / 32u) & ~3u);
    if (!nir ||
        nir->info.stage != MESA_SHADER_COMPUTE ||
        nir->scratch_size == 0u ||
        nir->scratch_size > max_frame_bytes ||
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
    const auto &size = nir->info.workgroup_size;
    const uint32_t fixed_wg_threads =
        nir->info.workgroup_size_variable ? 0u : nvair_workgroup_threads(size[0], size[1], size[2]);
    // Only the primary variable shader can lower the pipeline limit. Edge shaders must honor it.
    const uint32_t required = nir->info.workgroup_size_variable && opts && opts->nonuniform_dispatch
                                  ? refl.max_threads_per_threadgroup
                                  : fixed_wg_threads;
    const uint32_t aligned_threads = ALIGN_POT(required, NVAIR_WARP_SIZE);
    const uint32_t wg_smem = aligned_threads * frame_bytes;
    if (wg_smem > 1024u * nv_gpu_profile(dev.sm)->limits.metal_shared_kib) {
        return false;
    }
    if (!nir->info.workgroup_size_variable) {
        const uint32_t wg_warps = aligned_threads / NVAIR_WARP_SIZE;
        if (aligned_threads == 0u || ALIGN_POT(wg_smem, kSharedMemoryAlignment) > UINT16_MAX) {
            return false;
        }
        const uint32_t resident_wgs = sm_max_smem / wg_smem;
        if (resident_wgs == 0u || (wg_warps < 8u && resident_wgs * wg_warps < 8u)) {
            return false;
        }
    }

    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }

    bool vector_frame = nir->scratch_size % 16u == 0u;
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
            vector_frame &= bits == 32u &&
                            comps == 4u &&
                            nir_intrinsic_align(intrin) >= 16u &&
                            (!is_store || nir_intrinsic_write_mask(intrin) == 0xfu);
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
    if (impl->structured &&
        stack_accesses &&
        frame_bytes >= 64u &&
        frame_bytes <= 128u &&
        frame_bytes % 8u == 0u &&
        usesPrivateWordStack(ops)) {
        *stack_accesses = static_cast<uint32_t>(ops.size());
    }
    if (split_stack) {
        if (!stack_accesses || !*stack_accesses) {
            return false;
        }
        frame_bytes /= 2u;
        upper = nir_local_variable_create(impl, glsl_array_type(glsl_uint_type(), frame_bytes / 4u, 0), nullptr);
    }

    nir_builder b = nir_builder_create(impl);
    b.cursor = nir_before_impl(impl);
    // Interleave whole vectors across lanes only when every access agrees on the same layout.
    const uint32_t lane_bytes = vector_frame ? 16u : 4u;
    nir_def *thread_base = nullptr;
    if (fixed_wg_threads > 0u && fixed_wg_threads <= 32u) {
        thread_base = nir_imul_imm(&b, nir_load_subgroup_invocation(&b), lane_bytes);
    } else {
        nir_def *tid = nir_load_local_invocation_index(&b);
        nir_def *warp_id = nir_ushr_imm(&b, tid, 5);
        nir_def *lane_id = nir_iand_imm(&b, tid, 31);
        thread_base = nir_iadd(&b, nir_imul_imm(&b, warp_id, 32u * frame_bytes), nir_imul_imm(&b, lane_id, lane_bytes));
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
            return nir_iadd_imm(&b, thread_base, soff);
        }
        nir_def *eoff = nir_iadd_imm(&b, base_off, delta);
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

    auto emit_store_shared = [&](nir_def *val, nir_def *addr, uint32_t align) {
        _nir_store_shared_indices idx {};
        idx.align_mul = align;
        _nir_build_store_shared(&b, val, addr, idx);
    };
    auto emit_load_shared = [&](unsigned bits, nir_def *addr, uint32_t align) {
        _nir_load_shared_indices idx {};
        idx.align_mul = align;
        return _nir_build_load_shared(&b, vector_frame ? 4u : 1u, bits, addr, idx);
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
        if (vector_frame) {
            nir_def *addr = emit_smem_addr(base_is_const, base_cval, base_off, 0u, lane_bytes, amul, aoff);
            if (is_store) {
                emit_store_shared(intrin->src[0].ssa, addr, lane_bytes);
                nir_instr_remove(&intrin->instr);
            } else {
                nir_def_replace(&intrin->def, emit_load_shared(32u, addr, lane_bytes));
            }
            continue;
        }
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
                emit_store_shared(intrin->src[0].ssa, addr, 4u);
            } else {
                shared_value = emit_load_shared(32u, addr, 4u);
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
                    emit_store_shared(
                        lo, emit_smem_addr(base_is_const, base_cval, base_off, delta, 4u, amul, aoff), 4u);
                    emit_store_shared(
                        hi, emit_smem_addr(base_is_const, base_cval, base_off, delta + 4u, 4u, amul, aoff), 4u);
                } else {
                    emit_store_shared(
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
                    nir_def *lo = emit_load_shared(
                        32u, emit_smem_addr(base_is_const, base_cval, base_off, delta, 4u, amul, aoff), 4u);
                    nir_def *hi = emit_load_shared(
                        32u, emit_smem_addr(base_is_const, base_cval, base_off, delta + 4u, 4u, amul, aoff), 4u);
                    elems[c] = nir_pack_64_2x32_split(&b, lo, hi);
                } else {
                    elems[c] = emit_load_shared(
                        bits, emit_smem_addr(base_is_const, base_cval, base_off, delta, ebytes, amul, aoff), ebytes);
                }
            }
            nir_def *res = (comps == 1u) ? elems[0] : nir_vec(&b, elems, comps);
            nir_def_replace(&intrin->def, res);
        }
    }

    nir_progress(true, impl, upper ? nir_metadata_none : nir_metadata_control_flow);
    if (upper) {
        struct set *upper_only = _mesa_pointer_set_create(nullptr);
        _mesa_set_add(upper_only, upper);
        nir_lower_indirect_var_derefs_to_if_else_trees(nir, upper_only);
        _mesa_set_destroy(upper_only, nullptr);
        nir_lower_vars_to_ssa(nir);
        nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);
        nir_opt_dce(nir);
    }
    nir->scratch_size = 0u;
    nir->info.shared_size = (nir->info.workgroup_size_variable ? NVAIR_WARP_SIZE : aligned_threads) * frame_bytes;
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
        } else if (instr->type == nir_instr_type_phi) {
            ++phis;
        } else if (instr->type != nir_instr_type_alu && instr->type != nir_instr_type_load_const) {
            return 0;
        }
    }
    arithmetic = !reads;
    if (arithmetic) {
        // Amortize the backedge of a short recurrence, keeping the cloned body within the two-way read budget.
        return phis >= 2u && cost <= 13u ? 4u : 0u;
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

unsigned nvair_opt_global_chunks(nir_shader *shader) {
    nir_load_store_vectorize_options options {};
    options.modes = nir_var_mem_global;
    options.callback = [](unsigned mul,
                          unsigned offset,
                          unsigned bits,
                          unsigned count,
                          int64_t hole,
                          nir_intrinsic_instr *low,
                          nir_intrinsic_instr *high,
                          void *) {
        const unsigned bytes = count * (bits / CHAR_BIT);
        return hole <= 0 &&
               (count <= 4 || std::has_single_bit(count)) &&
               bytes <= sizeof(uint32_t) * 4 &&
               bytes <= nir_combined_align(mul, offset) &&
               !((nir_intrinsic_access(low) | nir_intrinsic_access(high)) & (ACCESS_VOLATILE | ACCESS_COHERENT));
    };
    nir_opt_load_store_vectorize(shader, &options);

    // The backend recovers alignment from address arithmetic. Freeze the selected widths before splitting.
    unsigned triples = 0;
    bool split = false;
    nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
        nir_foreach_instr(ins, block) {
            if (ins->type != nir_instr_type_intrinsic)
                continue;
            auto *op = nir_instr_as_intrinsic(ins);
            if (op->intrinsic != nir_intrinsic_load_global && op->intrinsic != nir_intrinsic_load_global_constant)
                continue;
            nir_intrinsic_set_access(op,
                                     static_cast<gl_access_qualifier>(nir_intrinsic_access(op) | ACCESS_KEEP_SCALAR));
            split |= !std::has_single_bit(unsigned(op->num_components));
#ifdef DEBUG
            triples += op->num_components == 3;
#endif
        }
    }
    if (split) {
        nir_lower_mem_access_bit_sizes_options exact {};
        exact.modes = static_cast<nir_variable_mode>(nir_var_mem_global | nir_var_mem_constant);
        exact.callback = [](nir_intrinsic_op op,
                            uint8_t bytes,
                            uint8_t bits,
                            uint32_t,
                            uint32_t,
                            bool,
                            gl_access_qualifier,
                            const void *) {
            auto count = static_cast<uint8_t>(bytes * CHAR_BIT / bits);
            if (op == nir_intrinsic_load_global || op == nir_intrinsic_load_global_constant)
                count = std::bit_floor(count);
            return nir_mem_access_size_align {count, bits, 1, nir_mem_access_shift_method_scalar};
        };
        nir_lower_mem_access_bit_sizes(shader, &exact);
    }
    return triples;
}

static constexpr auto kImmutableAccess = static_cast<gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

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
                if (barriers ||
                    (nir_intrinsic_access(op) && nir_intrinsic_access(op) != kImmutableAccess) ||
                    op->def.num_components != 1 ||
                    op->def.bit_size != 32)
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
            nir_intrinsic_access(load) != (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER) ||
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

// Even multiples of a byte pitch guarantee nothing about the binding's low bits.
// Use byte alignment for the whole stream except for guarded wide reads.
void nvair_lower_byte_pitch_reads(nir_function_impl *impl) {
    std::unordered_map<nir_def *, std::vector<nir_intrinsic_instr *>> streams;
    nir_foreach_block(block, impl) {
        nir_foreach_instr(ins, block) {
            if (ins->type != nir_instr_type_intrinsic)
                continue;
            auto *load = nir_instr_as_intrinsic(ins);
            if ((load->intrinsic != nir_intrinsic_load_global &&
                 load->intrinsic != nir_intrinsic_load_global_constant) ||
                load->def.bit_size != 32 ||
                nir_intrinsic_align_mul(load) > sizeof(uint32_t) ||
                (nir_intrinsic_access(load) & (ACCESS_COHERENT | ACCESS_VOLATILE)))
                continue;
            auto *base = load->src[0].ssa;
            while (auto *add = nir_def_as_alu_or_null(base)) {
                if (add->op != nir_op_iadd)
                    break;
                base = add->src[0].src.ssa;
            }
            auto *node = &nir_def_block(base)->cf_node;
            if (nir_def_is_phi(base) && node->parent->type == nir_cf_node_loop && nir_cf_node_is_first(node))
                streams[base].push_back(load);
        }
    }
    for (const auto &[base, loads] : streams) {
        if (std::any_of(loads.begin(), loads.end(), [](auto *load) { return nir_intrinsic_align(load) == 1; }))
            for (auto *load : loads)
                nir_intrinsic_set_align(load, 1, 0);
    }
}

// Check both addresses together so scalar reductions can use word loads on aligned lanes.
static bool align_read_pair(nir_loop *loop) {
    if (!read_loop_exit(loop))
        return false;
    nir_intrinsic_instr *loads[2] {};
    unsigned count = 0;
    nir_foreach_instr(instr, nir_loop_first_block(loop)) {
        if (instr->type == nir_instr_type_intrinsic) {
            auto *read = nir_instr_as_intrinsic(instr);
            if (count == 2 ||
                read->intrinsic != nir_intrinsic_load_global ||
                nir_intrinsic_access(read) ||
                read->def.num_components != 1 ||
                read->def.bit_size != 32 ||
                read->src[0].ssa->bit_size != 64 ||
                nir_intrinsic_align_mul(read) >= 4 ||
                nir_intrinsic_align_offset(read))
                return false;
            loads[count++] = read;
        } else if (count == 1 && instr->type == nir_instr_type_alu) {
            auto *alu = nir_instr_as_alu(instr);
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
                if (alu->src[i].src.ssa == &loads[0]->def)
                    return false;
        } else if (instr->type != nir_instr_type_alu &&
                   instr->type != nir_instr_type_load_const &&
                   instr->type != nir_instr_type_phi) {
            return false;
        }
    }
    if (count != 2)
        return false;
    auto b = nir_builder_at(nir_before_instr(&loads[1]->instr));
    auto *low = nir_ior(&b, nir_u2u32(&b, loads[0]->src[0].ssa), nir_u2u32(&b, loads[1]->src[0].ssa));
    auto *aligned = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, low, 3), 0));
    auto emit = [&](nir_intrinsic_instr *load, bool wide) {
        unsigned mul = wide ? 4 : nir_intrinsic_align_mul(load);
        return nir_load_global(&b, 1, 32, load->src[0].ssa, gl_access_qualifier(0), mul);
    };
    nir_def *wide[] {emit(loads[0], true), emit(loads[1], true)};
    nir_push_else(&b, aligned);
    nir_def *narrow[] {emit(loads[0], false), emit(loads[1], false)};
    nir_pop_if(&b, aligned);
    for (unsigned i = 0; i < 2; ++i)
        nir_def_replace(&loads[i]->def, nir_if_phi(&b, wide[i], narrow[i]));
    return true;
}

static nir_intrinsic_instr *vector_read(nir_block *block) {
    nir_intrinsic_instr *load = nullptr;
    nir_foreach_instr(instr, block) {
        if (!load && instr->type == nir_instr_type_intrinsic) {
            load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic != nir_intrinsic_load_global ||
                nir_intrinsic_access(load) ||
                load->num_components != 4 ||
                nir_intrinsic_align_offset(load))
                return nullptr;
        } else if (!load ||
                   instr->type != nir_instr_type_alu ||
                   nir_instr_as_alu(instr)->op != nir_op_mov ||
                   nir_instr_as_alu(instr)->src[0].src.ssa != &load->def) {
            return nullptr;
        }
    }
    return load;
}

// Taking the narrow path must preserve every component even when the wide path was legal.
static nir_def *guarded_read_address(nir_if *branch) {
    if (!branch ||
        branch->control != nir_selection_control_none ||
        !exec_list_is_singular(&branch->then_list) ||
        !exec_list_is_singular(&branch->else_list))
        return nullptr;
    auto *wide = vector_read(nir_if_first_then_block(branch));
    auto *narrow = vector_read(nir_if_first_else_block(branch));
    if (!wide ||
        !narrow ||
        wide->def.bit_size != narrow->def.bit_size ||
        wide->src[0].ssa != narrow->src[0].ssa ||
        nir_intrinsic_align(wide) <= nir_intrinsic_align(narrow))
        return nullptr;
    auto *join = nir_cf_node_cf_tree_next(&branch->cf_node);
    // Grouping single-use rows can extend their live ranges enough to lose a resident group.
    bool reused = false;
    nir_foreach_phi(phi, join) {
        reused |= !nir_def_is_unused(&phi->def) && !list_is_singular(&phi->def.uses);
        auto *a = nir_phi_get_src_from_block(phi, wide->instr.block)->src.ssa;
        auto *b = nir_phi_get_src_from_block(phi, narrow->instr.block)->src.ssa;
        for (unsigned i = 0; i < phi->def.num_components; ++i) {
            auto x = nir_scalar_resolved(a, i);
            auto y = nir_scalar_resolved(b, i);
            if (x.def != &wide->def || y.def != &narrow->def || x.comp != y.comp)
                return nullptr;
        }
    }
    return reused ? wide->src[0].ssa : nullptr;
}

static bool extend_vector_reads(
    nir_builder &b, nir_if **group, unsigned count, nir_block *join, nir_if *next, nir_def *addr) {
    // Keep arithmetic that consumes a previous read in SSA order. Only independent ALU may move up.
    auto dependent = [&](nir_def *def) {
        auto *src = nir_def_instr(def);
        if (src->block == join)
            return src->pass_flags != 0;
        for (unsigned i = 1; i < count; ++i)
            if (&src->block->cf_node == nir_cf_node_prev(&group[i]->cf_node))
                return true;
        return false;
    };
    nir_foreach_instr(instr, join) {
        instr->pass_flags = instr->type == nir_instr_type_phi;
        if (instr->type == nir_instr_type_alu) {
            auto *op = nir_instr_as_alu(instr);
            for (unsigned i = 0; i < nir_op_infos[op->op].num_inputs; ++i)
                instr->pass_flags |= dependent(op->src[i].src.ssa);
        } else if (!instr->pass_flags && instr->type != nir_instr_type_load_const) {
            return false;
        }
    }
    if (dependent(addr) || dependent(next->condition.ssa))
        return false;
    auto after = nir_after_cf_node_and_phis(&next->cf_node);
    nir_foreach_instr_safe(instr, join) {
        if (instr->type == nir_instr_type_phi)
            continue;
        if (instr->pass_flags) {
            nir_instr_move(after, instr);
            after = nir_after_instr(instr);
        } else {
            nir_instr_move(nir_before_cf_node(&group[0]->cf_node), instr);
        }
    }
    b.cursor = nir_before_cf_node(&group[0]->cf_node);
    auto *both = nir_iand(&b, group[0]->condition.ssa, next->condition.ssa);
    for (unsigned i = 0; i < count; ++i)
        nir_src_rewrite(&group[i]->condition, both);
    nir_src_rewrite(&next->condition, both);
    return true;
}

static void group_vector_reads(nir_shader *shader) {
    auto *impl = nir_shader_get_entrypoint(shader);
    auto b = nir_builder_create(impl);
    // Eight simultaneous vector reads can force a lower-occupancy kernel.
    nir_if *group[4];
    unsigned count = 0, largest = 1;
    nir_foreach_block(block, impl) {
        auto *branch = nir_block_get_following_if(block);
        auto *addr = guarded_read_address(branch);
        if (!addr)
            continue;
        if (count == std::size(group))
            count = 0;
        if (count && (nir_cf_node_prev(&block->cf_node) != &group[count - 1]->cf_node ||
                      !extend_vector_reads(b, group, count, block, branch, addr)))
            count = 0;
        group[count++] = branch;
        largest = std::max(count, largest);
    }
    if (nir_progress(largest > 1, impl, nir_metadata_control_flow)) {
        // Each Mesa pass merges adjacent pairs of branches with identical predicates.
        while (largest > 1 && nir_opt_if(shader, nir_opt_if_optimize_phi_true_false))
            largest = (largest + 1) / 2;
    }
}

struct RowReads {
    nir_if *guard;
    nir_def *base;
    nir_def *pitch;
    unsigned first;
    std::vector<nir_intrinsic_instr *> loads;
};

// Match base + zext32(row * pitch). The product must wrap before pointer addition.
static bool match_row(nir_loop *loop, RowReads &group, nir_def *address, std::vector<nir_def *> &terms) {
    auto *pre = nir_loop_predecessor_block(loop);
    if (address->bit_size != 64 || address->num_components != 1)
        return false;
    if (nir_def_is_phi(address) && nir_def_block(address) == nir_loop_first_block(loop)) {
        if (!group.loads.empty())
            return false;
        auto *phi = nir_def_as_phi(address);
        auto *back = nir_phi_get_src_from_block(phi, nir_loop_last_block(loop))->src.ssa;
        auto *step = nir_def_as_alu_or_null(back);
        if (!step ||
            step->op != nir_op_iadd ||
            step->src[0].src.ssa != address ||
            !nir_alu_src_is_trivial_ssa(&step->src[1], 1) ||
            nir_def_block(step->src[1].src.ssa)->index > pre->index)
            return false;
        terms.push_back(nir_phi_get_src_from_block(phi, pre)->src.ssa);
        terms.push_back(step->src[1].src.ssa);
        group.base = address;
        group.first = 0;
        group.pitch = nullptr;
        return true;
    }
    auto *add = nir_def_as_alu_or_null(address);
    if (!add ||
        add->op != nir_op_iadd ||
        add->src[0].src.ssa != group.base ||
        !nir_alu_src_is_trivial_ssa(&add->src[1], 1))
        return false;
    auto *extend = nir_def_as_alu_or_null(add->src[1].src.ssa);
    if (!extend || extend->op != nir_op_u2u64 || !nir_alu_src_is_trivial_ssa(&extend->src[0], 1))
        return false;
    auto *offset = extend->src[0].src.ssa;
    if (offset->bit_size != 32)
        return false;
    const unsigned row = group.first + group.loads.size();
    if (row == 1) {
        if (nir_def_block(offset)->index > pre->index)
            return false;
        terms.push_back(offset);
        group.pitch = offset;
        return true;
    }
    auto *mul = nir_def_as_alu_or_null(offset);
    if (!mul || (mul->op != nir_op_imul && mul->op != nir_op_ishl))
        return false;
    const unsigned i = mul->op == nir_op_imul && mul->src[1].src.ssa == group.pitch ? 1u : 0u;
    if (mul->src[i].src.ssa != group.pitch || !nir_src_is_const(mul->src[1 - i].src))
        return false;
    auto factor = nir_alu_src_as_uint(mul->src[1 - i]);
    return mul->op == nir_op_ishl ? std::has_single_bit(row) && factor == static_cast<unsigned>(std::countr_zero(row))
                                  : factor == row;
}

// Share one byte-safe vector read across the rows, keeping the original arithmetic in SSA.
static void roll_narrow_reads(const RowReads &group) {
    auto b = nir_builder_at(nir_before_cf_node(&group.guard->cf_node));
    auto *first = nir_imm_int(&b, group.first);
    auto *inner = nir_push_loop(&b);
    inner->control = nir_loop_control_dont_unroll;
    auto phi = [&](nir_def *seed) {
        auto *p = nir_phi_instr_create(b.shader);
        nir_def_init(&p->instr, &p->def, seed->num_components, seed->bit_size);
        nir_phi_instr_add_src(p, nir_loop_predecessor_block(inner), seed);
        return p;
    };
    auto *row = phi(first);
    auto *offset = nir_imul(&b, &row->def, group.pitch);
    auto *addr = nir_iadd(&b, group.base, nir_u2u64(&b, offset));
    auto *value = nir_load_global(&b, 4, 32, addr, gl_access_qualifier(0), 1);
    auto *next = nir_iadd_imm(&b, &row->def, 1);
    nir_break_if(&b, nir_ieq_imm(&b, next, group.first + group.loads.size()));
    auto *tail = nir_loop_last_block(inner);
    nir_pop_loop(&b, inner);
    b.cursor = nir_before_block(nir_loop_first_block(inner));
    nir_phi_instr_add_src(row, tail, next);
    nir_builder_instr_insert(&b, &row->instr);
    // At the break the last row is live and each preceding row is one backedge older.
    for (unsigned i = group.loads.size(); i-- > 0;) {
        nir_def_replace(&group.loads[i]->def, value);
        if (i) {
            auto *carry = phi(nir_undef(&b, 4, 32));
            nir_phi_instr_add_src(carry, tail, value);
            nir_builder_instr_insert(&b, &carry->instr);
            value = &carry->def;
        }
    }
}

static bool match_row_reads(nir_loop *loop, RowReads &group, std::vector<nir_def *> &terms) {
    if (group.guard->control != nir_selection_control_none)
        return false;
    auto *wide = nir_if_first_then_block(group.guard);
    auto *narrow = nir_if_first_else_block(group.guard);
    for (auto *block : {narrow, wide}) {
        unsigned count = 0;
        nir_foreach_instr(ins, block) {
            if (ins->type == nir_instr_type_alu && nir_instr_as_alu(ins)->op == nir_op_mov)
                continue;
            if (ins->type != nir_instr_type_intrinsic)
                return false;
            auto *op = nir_instr_as_intrinsic(ins);
            if (op->intrinsic != nir_intrinsic_load_global ||
                nir_intrinsic_access(op) ||
                op->def.num_components != 4 ||
                op->def.bit_size != 32 ||
                nir_intrinsic_align_offset(op))
                return false;
            if (block == narrow) {
                if (nir_intrinsic_align_mul(op) >= 16 || !match_row(loop, group, op->src[0].ssa, terms))
                    return false;
                group.loads.push_back(op);
            } else if (nir_intrinsic_align_mul(op) != 16 ||
                       count >= group.loads.size() ||
                       op->src[0].ssa != group.loads[count]->src[0].ssa) {
                return false;
            }
            ++count;
        }
        if (count != group.loads.size() || count < 2 || count > 4)
            return false;
    }
    auto *join = nir_cf_node_cf_tree_next(&group.guard->cf_node);
    if (!nir_first_phi_in_block(join))
        return false;
    nir_foreach_phi(phi, join) {
        auto *a = nir_phi_get_src_from_block(phi, wide)->src.ssa;
        auto *b = nir_phi_get_src_from_block(phi, narrow)->src.ssa;
        for (unsigned i = 0; i < phi->def.num_components; ++i) {
            auto x = nir_scalar_resolved(a, i);
            auto y = nir_scalar_resolved(b, i);
            if (x.comp != y.comp ||
                !nir_def_is_intrinsic(x.def) ||
                !nir_def_is_intrinsic(y.def) ||
                nir_def_block(x.def) != wide ||
                nir_def_block(y.def) != narrow ||
                nir_def_as_intrinsic(x.def)->src[0].ssa != nir_def_as_intrinsic(y.def)->src[0].ssa)
                return false;
        }
    }
    return true;
}

static bool specialize_reads(nir_shader *shader, nir_loop *loop) {
    auto *head = nir_loop_first_block(loop);
    if (nir_loop_has_continue_construct(loop) ||
        !nir_block_has_pred(head, nir_loop_last_block(loop)) ||
        !nir_block_has_pred(head, nir_loop_predecessor_block(loop)))
        return false;
    std::vector<nir_def *> terms;
    std::vector<RowReads> groups;
    bool found_exit = false;
    foreach_list_typed(nir_cf_node, node, node, &loop->body) {
        if (node->type == nir_cf_node_block) {
            nir_foreach_instr(ins, nir_cf_node_as_block(node)) {
                if (ins->type != nir_instr_type_alu &&
                    ins->type != nir_instr_type_phi &&
                    ins->type != nir_instr_type_load_const)
                    return false;
            }
            continue;
        }
        if (node->type != nir_cf_node_if || found_exit)
            return false;
        auto *branch = nir_cf_node_as_if(node);
        if (!exec_list_is_singular(&branch->then_list) || !exec_list_is_singular(&branch->else_list))
            return false;
        auto *body = nir_if_first_then_block(branch);
        if (nir_block_ends_in_break(body) &&
            exec_list_is_singular(&body->instr_list) &&
            nir_cf_list_is_empty_block(&branch->else_list)) {
            found_exit = true;
            continue;
        }
        RowReads group {branch, nullptr, nullptr, 0, {}};
        if (!groups.empty()) {
            const auto &prev = groups.back();
            group.base = prev.base;
            group.pitch = prev.pitch;
            group.first = prev.first + prev.loads.size();
        }
        if (!match_row_reads(loop, group, terms))
            return false;
        groups.push_back(std::move(group));
    }
    if (groups.size() < 2 || !found_exit)
        return false;

    // Preserve all values that escape the loop across the new join.
    nir_convert_loop_to_lcssa(loop);
    nir_lower_phis_to_regs_block(nir_loop_successor_block(loop), false);
    auto b = nir_builder_at(nir_before_cf_node(&loop->cf_node));
    // Aligned seeds, byte steps and pitches keep the low bits clear even on wraparound.
    auto *low = nir_imm_int(&b, 0);
    for (auto *term : terms)
        low = nir_ior(&b, low, nir_u2u32(&b, term));
    // A uniform choice avoids reconvergence across the two loops and their live accumulators.
    auto *aligned = nir_ieq_imm(&b, nir_iand_imm(&b, low, 15), 0);
    auto *all = nir_vote_all(&b, 1, aligned);
    // Clone with the wide arms selected, then roll only the original narrow arms.
    auto *take = nir_imm_true(&b);
    for (const auto &group : groups)
        nir_src_rewrite(&group.guard->condition, take);
    nir_cf_list body;
    b.cursor = nir_cf_extract(&body, nir_before_cf_node(&loop->cf_node), nir_after_cf_node(&loop->cf_node));
    auto *version = nir_push_if(&b, all);
    nir_cf_list_clone_and_reinsert(&body, &version->cf_node, b.cursor, nullptr);
    auto *fast = nir_block_get_following_loop(nir_if_first_then_block(version));
    nir_push_else(&b, version);
    nir_cf_reinsert(&body, b.cursor);
    nir_pop_if(&b, version);
    b.cursor = nir_before_cf_node(&loop->cf_node);
    auto *skip = nir_imm_false(&b);
    for (auto &group : groups) {
        nir_src_rewrite(&group.guard->condition, skip);
        roll_narrow_reads(group);
    }
    nir_progress(true, b.impl, nir_metadata_none);
    nir_lower_reg_intrinsics_to_ssa_impl(b.impl);
    nir_metadata_require(b.impl, nir_metadata_block_index);
    auto *pre = nir_loop_predecessor_block(fast);
    // Keep row pitch multiples in the aligned preheader.
    nir_foreach_block_in_cf_node(block, &fast->cf_node) {
        nir_foreach_instr_safe(ins, block) {
            if (ins->type != nir_instr_type_alu)
                continue;
            auto *alu = nir_instr_as_alu(ins);
            if ((alu->op == nir_op_imul || alu->op == nir_op_ishl) &&
                nir_def_block(alu->src[0].src.ssa)->index <= pre->index &&
                nir_def_block(alu->src[1].src.ssa)->index <= pre->index)
                nir_instr_move(nir_after_block(pre), ins);
        }
    }
    nir_progress(true, b.impl, nir_metadata_control_flow);
    nir_opt_dead_cf(shader);
    nir_opt_copy_prop(shader);
    nir_opt_cse(shader);
    nir_opt_dce(shader);
    return true;
}

bool nvair_specialize_reads(nir_shader *shader, unsigned budget) {
    auto *impl = nir_shader_get_entrypoint(shader);
    nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_instr_index);
    // Count the entire clone, including both arms and block boundaries, before changing control flow.
    const unsigned size = nir_impl_last_block(impl)->end_ip + 1;
    if (size >= budget)
        return false;
    nir_foreach_outermost_loop(loop, impl) {
        unsigned body = nir_loop_last_block(loop)->end_ip - nir_loop_first_block(loop)->start_ip + 1;
        if (body <= budget - size && specialize_reads(shader, loop))
            return true;
    }
    return false;
}

void nvair_opt_compute_branches(nir_shader *shader) {
    group_vector_reads(shader);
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
        progress |=
            align_read_pair(loop) || predicate_guarded_read(b, nir_block_get_following_if(nir_loop_first_block(loop)));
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

bool nvair_opt_pipeline_tiles(nir_shader *shader) {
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
    return nir_progress(progress, impl, nir_metadata_none);
}

// Recognize the last byte of a naturally aligned word. NAK may add width - 1 in 32 bits.
static nir_def *bounded_word(nir_builder &b, nir_def *addr, nir_def *condition, gl_access_qualifier access) {
    constexpr unsigned width = sizeof(uint32_t);
    auto *cmp = nir_def_as_alu_or_null(condition);
    if (!cmp || (cmp->op != nir_op_ult && cmp->op != nir_op_uge))
        return nullptr;
    const bool inclusive = cmp->op == nir_op_uge;
    auto &len = cmp->src[!inclusive];
    auto &limit = cmp->src[inclusive];
    if (len.src.ssa->bit_size != 32 || limit.src.ssa->num_components != 1)
        return nullptr;
    nir_def *base = addr, *offset = nullptr;
    if (nir_src_is_const(limit.src) && nir_alu_src_as_uint(limit) == width - !inclusive) {
        offset = nir_imm_int(&b, 0);
    } else {
        auto *last = nir_def_as_alu_or_null(limit.src.ssa);
        auto *add = nir_def_as_alu_or_null(addr);
        if (inclusive ||
            !last ||
            last->op != nir_op_iadd ||
            last->src[1].src.ssa->num_components != 1 ||
            !nir_src_is_const(last->src[1].src) ||
            nir_alu_src_as_uint(last->src[1]) != width - 1 ||
            !add ||
            add->op != nir_op_iadd ||
            add->src[0].src.ssa->num_components != 1 ||
            add->src[1].src.ssa->num_components != 1)
            return nullptr;
        offset = last->src[0].src.ssa;
        auto *wide = nir_def_as_alu_or_null(add->src[1].src.ssa);
        unsigned remainder;
        if (!wide ||
            wide->op != nir_op_u2u64 ||
            wide->src[0].src.ssa != offset ||
            offset->num_components != 1 ||
            !nir_mod_analysis(nir_get_scalar(offset, 0), nir_type_uint32, width, &remainder) ||
            remainder)
            return nullptr;
        base = add->src[0].src.ssa;
    }
    auto *length = nir_channel(&b, len.src.ssa, len.swizzle[0]);
    if (access == kImmutableAccess) {
        _nir_load_global_constant_bounded_indices idx {};
        idx.access = access;
        idx.align_mul = width;
        return _nir_build_load_global_constant_bounded(&b, 1, 32, base, offset, length, idx);
    }
    _nir_load_global_bounded_indices idx {};
    idx.align_mul = width;
    return _nir_build_load_global_bounded(&b, 1, 32, base, offset, length, idx);
}

// A loop back edge can bring a later store ahead of the next iteration's read.
static bool has_global_write_before(nir_block *block) {
    std::vector<nir_block *> pending {block};
    std::unordered_set<nir_block *> seen;
    while (!pending.empty()) {
        auto *current = pending.back();
        pending.pop_back();
        if (!seen.insert(current).second)
            continue;
        nir_foreach_instr(ins, current) {
            if (ins->type == nir_instr_type_call)
                return true;
            if (ins->type != nir_instr_type_intrinsic)
                continue;
            auto *op = nir_instr_as_intrinsic(ins);
            if (op->intrinsic == nir_intrinsic_store_shared ||
                op->intrinsic == nir_intrinsic_store_scratch ||
                (op->intrinsic == nir_intrinsic_barrier && nir_intrinsic_memory_modes(op) == nir_var_mem_shared))
                continue;
            if (!(nir_intrinsic_infos[op->intrinsic].flags & NIR_INTRINSIC_CAN_ELIMINATE))
                return true;
        }
        nir_foreach_pred(pred, current) pending.push_back(pred);
    }
    return false;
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
        (load->intrinsic != nir_intrinsic_load_global && load->intrinsic != nir_intrinsic_load_global_constant) ||
        &load->instr != nir_block_last_instr(then_block) ||
        nir_intrinsic_align(load) < 4u ||
        load->src[0].ssa->bit_size != 64)
        return false;
    const auto flags = nir_intrinsic_access(load);
    if (flags && flags != ACCESS_CAN_REORDER && flags != kImmutableAccess)
        return false;
    // Store vectorization cannot see an intervening bounded or predicated mutable read.
    const bool immutable = load->intrinsic == nir_intrinsic_load_global_constant || (flags & ACCESS_CAN_REORDER);
    if (!immutable && has_global_write_before(nir_cf_node_as_block(nir_cf_node_prev(&branch->cf_node))))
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
    auto *addr = load->src[0].ssa;
    const auto access = immutable ? kImmutableAccess : flags;
    // Keep loop predicates explicit so read-ahead can mask the final iteration.
    auto *val = branch->cf_node.parent->type == nir_cf_node_function
                    ? bounded_word(b, addr, branch->condition.ssa, access)
                    : nullptr;
    if (!val) {
        _nir_load_global_nv_indices idx {};
        idx.access = access;
        idx.align_mul = nir_intrinsic_align_mul(load);
        idx.align_offset = nir_intrinsic_align_offset(load);
        val = _nir_build_load_global_nv(&b, 1, 32, addr, nir_imm_int64(&b, 0), branch->condition.ssa, idx);
    }
    nir_def_replace(&phi->def, val);
    nir_cf_node_remove(&branch->cf_node);
    return true;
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
    if (nir_progress(progress, impl, nir_metadata_none)) {
        nir_opt_cse(shader);
        nir_opt_dce(shader);
    }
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
        bool has_nested_loop = false;
    };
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
                    if (instr->type == nir_instr_type_intrinsic) {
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
                }
                out->instr_count += inner.instr_count;
                out->exec_barriers += inner.exec_barriers;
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
                    nir_def *src_val = psrc->src.ssa;
                    // Work on an empty backedge makes opt_if split the induction update into a second phi.
                    if (nir_def_block(src_val) == block &&
                        nir_def_is_alu(src_val) &&
                        !nir_block_contains_work(psrc->pred))
                        b.cursor = nir_after_def(src_val);
                    else
                        b.cursor = nir_after_block_before_jump(psrc->pred);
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
                const uint32_t lane = static_cast<uint32_t>(nir_alu_src_as_uint(alu->src[1]));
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
                const uint32_t mask = static_cast<uint32_t>(nir_alu_src_as_uint(alu->src[c0 ? 0 : 1]));
                nir_def *v = src_scalar(c0 ? alu->src[1] : alu->src[0]);
                if (mask == 0xFFu && v && v->bit_size == 32u) {
                    nir_instr *vi = nir_def_instr(v);
                    if (vi->type == nir_instr_type_alu) {
                        nir_alu_instr *va = nir_instr_as_alu(vi);
                        if (va->op == nir_op_ushr && nir_src_is_const(va->src[1].src)) {
                            const uint32_t sh = static_cast<uint32_t>(nir_alu_src_as_uint(va->src[1]));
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
            if (nir_alu_src_as_uint(alu->src[1]) == 24u) {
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
            if (nir_alu_src_as_uint(alu->src[1]) == 24u) {
                nir_def *v = src_scalar(alu->src[0]);
                if (v && v->bit_size == 32u) {
                    nir_instr *vi = nir_def_instr(v);
                    if (vi->type == nir_instr_type_alu) {
                        nir_alu_instr *va = nir_instr_as_alu(vi);
                        if (va->op == nir_op_ishl && nir_src_is_const(va->src[1].src)) {
                            const uint32_t sh = static_cast<uint32_t>(nir_alu_src_as_uint(va->src[1]));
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

nir_def *match_disjoint_ior(nir_def *index, uint64_t &offset) {
    auto *op = nir_def_as_alu_or_null(index);
    if (!op || op->op != nir_op_ior || index->bit_size != 32u || index->num_components != 1u)
        return nullptr;

    const unsigned c = nir_src_is_const(op->src[1].src) ? 1u : 0u;
    if (!nir_src_is_const(op->src[c].src))
        return nullptr;
    const uint64_t value = nir_alu_src_as_uint(op->src[c]);
    auto *base = op->src[1u - c].src.ssa;
    auto *alu = nir_def_as_alu_or_null(base);
    // Bit 31 must stay clear so signed and unsigned extensions agree without carry.
    if (!alu || base->num_components != 1u || !value || value > INT32_MAX)
        return nullptr;

    if (alu->op == nir_op_ishl && nir_src_is_const(alu->src[1].src)) {
        if (value >= (1ULL << (nir_alu_src_as_uint(alu->src[1]) & 31u)))
            return nullptr;
    } else if (alu->op == nir_op_iand) {
        const auto &mask = alu->src[nir_src_is_const(alu->src[1].src) ? 1 : 0];
        if (!nir_src_is_const(mask.src) || (nir_alu_src_as_uint(mask) & value))
            return nullptr;
    } else {
        return nullptr;
    }
    offset = value;
    return base;
}

// Hoist disjoint bit-OR constants out of 32->64-bit address extensions so NIR can fold offsets and vectorize.
bool nvair_opt_canonicalize_disjoint_ior_addr(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }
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
            uint64_t c = 0;
            nir_def *x = match_disjoint_ior(alu->src[0].src.ssa, c);
            if (!x) {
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

// Match a static 8x8 tile at offset + (lane & 7) * pitch, including its last 16-byte row.
static bool ldsm_tile(nir_intrinsic_instr *load, unsigned shared_size, unsigned &offset, unsigned &pitch) {
    if (load->intrinsic != nir_intrinsic_cmat_load_shared_nv ||
        nir_intrinsic_num_matrices(load) != 1 ||
        load->def.bit_size != 16 ||
        load->def.num_components != 2 ||
        nir_intrinsic_base(load) ||
        !nir_src_is_zero(load->src[1]) ||
        nir_src_bit_size(load->src[0]) != 32)
        return false;
    auto layout = nir_intrinsic_matrix_layout(load);
    if (layout != GLSL_MATRIX_LAYOUT_ROW_MAJOR && layout != GLSL_MATRIX_LAYOUT_COLUMN_MAJOR)
        return false;

    auto row = nir_scalar_resolved(load->src[0].ssa, 0);
    offset = 0;
    if (nir_scalar_is_alu(row) && nir_scalar_alu_op(row) == nir_op_iadd) {
        unsigned c = nir_scalar_is_const(nir_scalar_chase_alu_src(row, 1)) ? 1 : 0;
        auto base = nir_scalar_chase_alu_src(row, c);
        if (!nir_scalar_is_const(base))
            return false;
        offset = nir_scalar_as_uint(base);
        row = nir_scalar_chase_alu_src(row, 1 - c);
    }
    if (!nir_scalar_is_alu(row) || nir_scalar_alu_op(row) != nir_op_ishl)
        return false;
    auto shift = nir_scalar_chase_alu_src(row, 1);
    if (!nir_scalar_is_const(shift))
        return false;
    pitch = 1u << (nir_scalar_as_uint(shift) & 31);
    if (pitch < 16 || (offset & 15) || offset + 7ull * pitch + 16 > shared_size)
        return false;

    auto index = nir_scalar_chase_alu_src(row, 0);
    if (!nir_scalar_is_alu(index) || nir_scalar_alu_op(index) != nir_op_iand)
        return false;
    auto lane = nir_scalar_chase_alu_src(index, 0);
    auto mask = nir_scalar_chase_alu_src(index, 1);
    return nir_scalar_is_const(mask) &&
           nir_scalar_as_uint(mask) == 7 &&
           nir_scalar_is_intrinsic(lane) &&
           nir_scalar_intrinsic_op(lane) == nir_intrinsic_load_subgroup_invocation;
}

bool nvair_opt_fuse_ldsm(nir_shader *nir) {
    auto *impl = nir_shader_get_entrypoint(nir);
    if (!impl)
        return false;
    bool progress = false;
    nir_foreach_block(block, impl) {
        nir_intrinsic_instr *loads[4];
        int64_t offsets[4];
        unsigned count = 0, pitch = 0;
        auto flush = [&] {
            if (count >= 2) {
                unsigned n = count == 4 ? 4 : 2;
                // Keep loop-invariant address arithmetic with the first tile's address.
                auto b = nir_builder_at(nir_after_def(loads[0]->src[0].ssa));
                auto *lane = nir_load_subgroup_invocation(&b);
                // Lane bits 3 and 4 select tiles. Ignoring bit 4 for x2 repeats valid rows on SM75.
                const int64_t delta = offsets[1] - offsets[0];
                auto *row = nir_iand_imm(&b, lane, delta == 8 * pitch ? 15 : 7);
                auto *addr = nir_imul_imm(&b, row, pitch);
                if (delta != 8 * pitch)
                    addr = nir_iadd(&b, addr, nir_imul_imm(&b, nir_iand_imm(&b, lane, 8), delta / 8));
                if (n == 4) {
                    auto *hi = nir_imul_imm(&b, nir_iand_imm(&b, lane, 16), (offsets[2] - offsets[0]) / 16);
                    addr = nir_iadd(&b, addr, hi);
                }
                addr = nir_iadd_imm(&b, addr, offsets[0]);
                b.cursor = nir_before_instr(&loads[0]->instr);
                _nir_cmat_load_shared_nv_indices idx {};
                idx.num_matrices = n;
                idx.matrix_layout = nir_intrinsic_matrix_layout(loads[0]);
                auto *tiles = _nir_build_cmat_load_shared_nv(&b, 2 * n, 16, addr, loads[0]->src[1].ssa, idx);
                for (unsigned i = 0; i < n; ++i)
                    nir_def_replace(&loads[i]->def, nir_channels(&b, tiles, 3u << (2 * i)));
                progress = true;
            }
            count = 0;
        };
        nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_load_const || (!count && instr->type != nir_instr_type_intrinsic))
                continue;
            if (instr->type == nir_instr_type_alu) {
                auto *alu = nir_instr_as_alu(instr);
                bool consumes = false;
                for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
                    for (unsigned j = 0; j < count; ++j)
                        consumes |= alu->src[i].src.ssa == &loads[j]->def;
                if (!consumes)
                    continue;
            }
            auto *load = instr->type == nir_instr_type_intrinsic ? nir_instr_as_intrinsic(instr) : nullptr;
            unsigned offset, stride;
            if (!load || !ldsm_tile(load, nir->info.shared_size, offset, stride)) {
                flush();
                continue;
            }
            // The high lane bit must shift both tiles of the pair by the same byte distance.
            if (count && (stride != pitch ||
                          nir_intrinsic_matrix_layout(load) != nir_intrinsic_matrix_layout(loads[0]) ||
                          (count == 3 && offset - offsets[2] != offsets[1] - offsets[0])))
                flush();
            pitch = stride;
            offsets[count] = offset;
            loads[count++] = load;
            if (count == 4)
                flush();
        }
        flush();
    }
    if (nir_progress(progress, impl, nir_metadata_control_flow)) {
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
    }
    return progress;
}

static uint32_t hmma_flags(nak_cmat_type type) {
    nak_nir_cmat_mul_add_flags flags {};
    flags.cmat_type = type;
    flags.a_type = flags.b_type = GLSL_TYPE_FLOAT16;
    return std::bit_cast<uint32_t>(flags);
}

// Fuse pairs of half-tile FP16 M16N8K8 cmat_muladd_nv sharing B into one full M16N8K8 (SM75+).
bool nvair_opt_fuse_hmma_m16(nir_shader *nir) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl) {
        return false;
    }

    const uint32_t kExpectedFlags = hmma_flags(NAK_CMAT_TYPE_M16N8K8_FLOAT);

    struct HalfComp {
        nir_def *ssa = nullptr;
        unsigned swiz = 0;
        bool is_const = false;
        uint64_t const_bits = 0;
    };

    auto src_comp_is_zero = [](const nir_alu_src &asrc) {
        return nir_src_is_const(asrc.src) && nir_alu_src_as_uint(asrc) == 0;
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

    for (unsigned round = 0; round < 64u; ++round) {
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

    const uint32_t kExpectedFlags = hmma_flags(NAK_CMAT_TYPE_M16N8K8_FLOAT);
    const uint32_t kFusedFlags = hmma_flags(NAK_CMAT_TYPE_M16N8K16_FLOAT);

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
        const bool half_tile = !full_tile &&
                               nir_src_is_const(va->src[2].src) &&
                               nir_src_is_const(va->src[3].src) &&
                               nir_alu_src_as_uint(va->src[2]) == 0 &&
                               nir_alu_src_as_uint(va->src[3]) == 0;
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

}
