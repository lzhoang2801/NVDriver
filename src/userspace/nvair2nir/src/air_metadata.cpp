//
// air_metadata.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvair_internal.hpp"

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace nvair {

static uint32_t count_agg_leaves(const AirModule &mod, uint32_t ty_id, int depth = 0) {
    if (depth > 16 || ty_id >= mod.types.size()) {
        return 1u;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Struct) {
        uint32_t total = 0u;
        for (uint32_t fty : t.fields) {
            total += count_agg_leaves(mod, fty, depth + 1);
        }
        return std::max<uint32_t>(1u, total);
    }
    if (t.kind == TypeKind::Array) {
        const uint64_t elem_leaves = count_agg_leaves(mod, t.elem_type, depth + 1);
        const uint64_t total = std::max<uint64_t>(1u, t.num_elems * elem_leaves);
        return static_cast<uint32_t>(std::min<uint64_t>(total, 64u));
    }
    return 1u;
}

static const AirMetadata *resolve_md_1based(const AirModule &mod, uint32_t ref) {
    if (ref == 0 || ref > mod.metadata.size()) {
        return nullptr;
    }
    return &mod.metadata[ref - 1];
}

static const AirMetadata *resolve_md_0based(const AirModule &mod, uint32_t ref) {
    if (ref >= mod.metadata.size()) {
        return nullptr;
    }
    return &mod.metadata[ref];
}

static bool md_as_string(const AirModule &mod, uint32_t ref_1based, std::string &out) {
    const AirMetadata *m = resolve_md_1based(mod, ref_1based);
    if (!m || m->kind != MdKind::String) {
        return false;
    }
    out = m->str;
    return true;
}

static bool md_as_u64(const AirModule &mod, uint32_t ref_1based, uint64_t &out) {
    const AirMetadata *m = resolve_md_1based(mod, ref_1based);
    if (!m || m->kind != MdKind::Value) {
        return false;
    }
    const AirValue *v = get_value(mod, nullptr, m->value_id);
    if (!v) {
        return false;
    }
    if (v->kind == ValueKind::ConstInt) {
        out = v->int_val;
        return true;
    }
    if (v->kind == ValueKind::ConstNull) {
        out = 0;
        return true;
    }
    return false;
}

static uint32_t md_as_function_idx(const AirModule &mod, uint32_t ref_1based) {
    const AirMetadata *m = resolve_md_1based(mod, ref_1based);
    if (!m || m->kind != MdKind::Value) {
        return kInvalidId;
    }
    const AirValue *v = get_value(mod, nullptr, m->value_id);
    if (!v || v->kind != ValueKind::Function) {
        return kInvalidId;
    }
    return v->func_index;
}

static void parse_mesh_io_tuple(const AirModule &mod, const AirMetadata &tup, uint32_t field_idx, AirOutDesc &desc) {
    desc.field_index = field_idx;
    size_t i = 0;
    while (i < tup.operands.size()) {
        std::string tag;
        if (!md_as_string(mod, tup.operands[i], tag)) {
            ++i;
            continue;
        }
        ++i;

        if (tag == "air.position") {
            desc.semantic = OutSemantic::Position;
        } else if (tag == "air.point_size") {
            desc.semantic = OutSemantic::PointSize;
        } else if (tag == "air.clip_distance") {
            desc.semantic = OutSemantic::ClipDistance;
            uint64_t cnt = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], cnt) && cnt > 0) {
                desc.array_size = static_cast<uint32_t>(cnt);
                desc.has_explicit_array_size = true;
                ++i;
            }
        } else if (tag == "air.clip_distance_array_size" || tag == "air.cull_distance_array_size") {
            uint64_t cnt = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], cnt) && cnt > 0) {
                desc.array_size = static_cast<uint32_t>(cnt);
                desc.has_explicit_array_size = true;
                ++i;
            }
        } else if (tag == "air.cull_distance") {
            desc.semantic = OutSemantic::CullDistance;
            uint64_t cnt = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], cnt) && cnt > 0) {
                desc.array_size = static_cast<uint32_t>(cnt);
                desc.has_explicit_array_size = true;
                ++i;
            }
        } else if (tag == "air.render_target_array_index") {
            desc.semantic = OutSemantic::Layer;
        } else if (tag == "air.viewport_array_index") {
            desc.semantic = OutSemantic::ViewportIndex;
        } else if (tag == "air.cull_primitive") {
            desc.semantic = OutSemantic::CullPrimitive;
        } else if (tag == "air.mesh_vertex_data" || tag == "air.mesh_primitive_data") {
            desc.semantic = OutSemantic::UserOutput;
            uint64_t idx = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], idx)) {
                desc.index = static_cast<uint32_t>(idx);
                ++i;
            }
            if (i < tup.operands.size()) {
                std::string aname;
                if (md_as_string(mod, tup.operands[i], aname) && aname.rfind("air.", 0) != 0) {
                    desc.attr_name = aname;
                    ++i;
                }
            }
        } else if (tag == "air.arg_type_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.type_name);
                ++i;
            }
        } else if (tag == "air.arg_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.name);
                ++i;
            }
        }
    }
}

static void parse_mesh_type_info(const AirModule &mod, const AirMetadata &info, AirEntryPoint &ep) {
    if (info.operands.size() < 6) {
        return;
    }
    std::string hdr;
    if (!md_as_string(mod, info.operands[0], hdr) || hdr != "air.mesh_type_info") {
        return;
    }

    uint32_t next_user_loc = 0;
    const AirMetadata *vtx_list = resolve_md_1based(mod, info.operands[1]);
    if (vtx_list && vtx_list->kind == MdKind::Tuple) {
        for (uint32_t oi = 0; oi < vtx_list->operands.size(); ++oi) {
            const AirMetadata *ot = resolve_md_1based(mod, vtx_list->operands[oi]);
            if (!ot || ot->kind != MdKind::Tuple) {
                continue;
            }
            AirOutDesc od;
            parse_mesh_io_tuple(mod, *ot, oi, od);
            if (od.semantic == OutSemantic::UserOutput) {
                od.user_loc = next_user_loc++;
            }
            ep.mesh_vertex_outs.push_back(std::move(od));
        }
    }

    const AirMetadata *prim_list = resolve_md_1based(mod, info.operands[2]);
    if (prim_list && prim_list->kind == MdKind::Tuple) {
        for (uint32_t oi = 0; oi < prim_list->operands.size(); ++oi) {
            const AirMetadata *ot = resolve_md_1based(mod, prim_list->operands[oi]);
            if (!ot || ot->kind != MdKind::Tuple) {
                continue;
            }
            AirOutDesc od;
            parse_mesh_io_tuple(mod, *ot, oi, od);
            if (od.semantic == OutSemantic::UserOutput) {
                od.user_loc = next_user_loc++;
            }
            ep.mesh_prim_outs.push_back(std::move(od));
        }
    }

    uint64_t mv = 0, mp = 0;
    if (md_as_u64(mod, info.operands[3], mv) && mv > 0) {
        ep.max_vertices = static_cast<uint16_t>(mv);
    }
    if (md_as_u64(mod, info.operands[4], mp) && mp > 0) {
        ep.max_primitives = static_cast<uint16_t>(mp);
    }
    std::string topo;
    if (md_as_string(mod, info.operands[5], topo)) {
        if (topo == "air.point") {
            ep.mesh_topology = 0;
        } else if (topo == "air.line") {
            ep.mesh_topology = 1;
        } else {
            ep.mesh_topology = 4;
        }
    }
}

static void parse_arg_tuple(const AirModule &mod, const AirMetadata &tup, AirArgDesc &desc, AirEntryPoint *ep) {
    if (tup.operands.empty()) {
        return;
    }
    uint64_t idx = 0;
    size_t i = 0;
    if (md_as_u64(mod, tup.operands[0], idx)) {
        desc.arg_index = static_cast<uint32_t>(idx);
        i = 1;
    }

    bool has_location_index = false;
    while (i < tup.operands.size()) {
        std::string tag;
        if (!md_as_string(mod, tup.operands[i], tag)) {
            ++i;
            continue;
        }
        ++i;

        if (tag == "air.buffer" || tag == "air.visible_function_table") {
            desc.semantic = ArgSemantic::Buffer;
        } else if (tag == "air.constant") {
            desc.semantic = ArgSemantic::Buffer;
            desc.address_space = 2u;
        } else if (tag == "air.default_uniform") {
            desc.semantic = ArgSemantic::Buffer;
            desc.is_gl_default_uniform = true;
            desc.address_space = 2u;
        } else if (tag == "air.uniform") {
            desc.semantic = ArgSemantic::Buffer;
            desc.is_gl_uniform = true;
            desc.address_space = 2u;
        } else if (tag == "air.vertex_transform_feedback") {
            desc.semantic = ArgSemantic::Buffer;
            desc.is_gl_tf_buffer = true;
            desc.address_space = 1u;
            uint64_t tf_idx = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], tf_idx)) {
                desc.gl_binding = static_cast<uint32_t>(tf_idx);
                desc.has_gl_binding = true;
                ++i;
            }
        } else if (tag == "air.indirect_buffer") {
            desc.semantic = ArgSemantic::IndirectBuffer;
        } else if (tag == "air.texture") {
            desc.semantic = ArgSemantic::Texture;
        } else if (tag == "air.sampler") {
            desc.semantic = ArgSemantic::Sampler;
        } else if (tag == "air.threadgroup") {
            desc.semantic = ArgSemantic::Threadgroup;
        } else if (tag == "air.payload") {
            desc.semantic = ArgSemantic::ObjectPayload;
        } else if (tag == "air.mesh_grid_properties") {
            desc.semantic = ArgSemantic::MeshGridProperties;
        } else if (tag == "air.mesh") {
            desc.semantic = ArgSemantic::Mesh;
            if (ep && i < tup.operands.size()) {
                const AirMetadata *mti = resolve_md_1based(mod, tup.operands[i]);
                if (mti && mti->kind == MdKind::Tuple) {
                    parse_mesh_type_info(mod, *mti, *ep);
                    ++i;
                }
            }
        } else if (tag == "air.vertex_input" || tag == "air.fragment_input") {
            desc.semantic = ArgSemantic::StageInput;
            if (i < tup.operands.size()) {
                uint64_t loc = 0;
                std::string aname;
                if (md_as_u64(mod, tup.operands[i], loc)) {
                    desc.user_loc = static_cast<uint32_t>(loc);
                    desc.has_explicit_location = true;
                    ++i;
                } else if (md_as_string(mod, tup.operands[i], aname) && aname.rfind("air.", 0) != 0) {
                    desc.attr_name = aname;
                    ++i;
                }
            }
        } else if (tag == "air.position") {
            desc.semantic = ArgSemantic::Position;
        } else if (tag == "air.vertex_id") {
            desc.semantic = ArgSemantic::VertexId;
        } else if (tag == "air.instance_id") {
            desc.semantic = ArgSemantic::InstanceId;
        } else if (tag == "air.base_vertex") {
            desc.semantic = ArgSemantic::BaseVertex;
        } else if (tag == "air.base_instance") {
            desc.semantic = ArgSemantic::BaseInstance;
        } else if (tag == "air.thread_position_in_grid") {
            desc.semantic = ArgSemantic::ThreadPosInGrid;
        } else if (tag == "air.thread_position_in_threadgroup") {
            desc.semantic = ArgSemantic::ThreadPosInThreadgroup;
        } else if (tag == "air.threadgroup_position_in_grid") {
            desc.semantic = ArgSemantic::ThreadgroupPosInGrid;
        } else if (tag == "air.thread_index_in_threadgroup") {
            desc.semantic = ArgSemantic::ThreadIndexInThreadgroup;
        } else if (tag == "air.thread_index_in_simdgroup") {
            desc.semantic = ArgSemantic::ThreadIndexInSimdgroup;
        } else if (tag == "air.simdgroup_index_in_threadgroup") {
            desc.semantic = ArgSemantic::SimdgroupIndexInThreadgroup;
        } else if (tag == "air.threads_per_grid") {
            desc.semantic = ArgSemantic::ThreadsPerGrid;
        } else if (tag == "air.threadgroups_per_grid") {
            desc.semantic = ArgSemantic::ThreadgroupsPerGrid;
        } else if (tag == "air.threads_per_threadgroup") {
            desc.semantic = ArgSemantic::ThreadsPerThreadgroup;
        } else if (tag == "air.dispatch_threads_per_threadgroup") {
            desc.semantic = ArgSemantic::DispatchThreadsPerThreadgroup;
        } else if (tag == "air.threads_per_simdgroup") {
            desc.semantic = ArgSemantic::ThreadsPerSimdgroup;
        } else if (tag == "air.simdgroups_per_threadgroup") {
            desc.semantic = ArgSemantic::SimdgroupsPerThreadgroup;
        } else if (tag == "air.front_facing") {
            desc.semantic = ArgSemantic::FrontFacing;
        } else if (tag == "air.sample_id") {
            desc.semantic = ArgSemantic::SampleId;
        } else if (tag == "air.sample_mask" || tag == "air.sample_mask_in") {
            desc.semantic = ArgSemantic::SampleMask;
        } else if (tag == "air.primitive_id") {
            desc.semantic = ArgSemantic::PrimitiveId;
        } else if (tag == "air.point_coord") {
            desc.semantic = ArgSemantic::PointCoord;
        } else if (tag == "air.barycentric_coord") {
            desc.semantic = ArgSemantic::BarycentricCoord;
        } else if (tag == "air.render_target_array_index") {
            desc.semantic = ArgSemantic::Layer;
        } else if (tag == "air.render_target" || tag == "air.color") {
            desc.semantic = ArgSemantic::ColorInput;
            uint64_t rt = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], rt)) {
                ++i;
            }
        } else if (tag == "air.viewport_array_index") {
            desc.semantic = ArgSemantic::ViewportIndex;
        } else if (tag == "air.buffer_size") {
            uint64_t sz = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], sz)) {
                desc.buffer_size = static_cast<uint32_t>(sz);
                ++i;
            }
        } else if (tag == "air.binding") {
            uint64_t b = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], b)) {
                desc.gl_binding = static_cast<uint32_t>(b);
                desc.has_gl_binding = true;
                if (!has_location_index) {
                    desc.location_index = static_cast<uint32_t>(b);
                }
                ++i;
            }
        } else if (tag == "air.location") {
            uint64_t loc = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], loc)) {
                desc.location_index = static_cast<uint32_t>(loc);
                has_location_index = true;
                ++i;
            }
        } else if (tag == "air.location_index") {
            uint64_t loc = 0, arr = 1;
            if (i < tup.operands.size()) {
                if (md_as_u64(mod, tup.operands[i], loc)) {
                    desc.location_index = static_cast<uint32_t>(loc);
                    has_location_index = true;
                    ++i;
                } else {
                    const AirMetadata *lm = resolve_md_1based(mod, tup.operands[i]);
                    if (lm && lm->kind == MdKind::Value) {
                        desc.location_global_val = lm->value_id;
                        has_location_index = true;
                        ++i;
                    }
                }
            }
            if (i < tup.operands.size()) {
                if (md_as_u64(mod, tup.operands[i], arr)) {
                    desc.array_size = static_cast<uint32_t>(arr > 0 ? arr : 1);
                    ++i;
                } else {
                    const AirMetadata *am = resolve_md_1based(mod, tup.operands[i]);
                    if (am && am->kind == MdKind::Value) {
                        ++i;
                    }
                }
            }
        } else if (tag == "air.address_space") {
            uint64_t as = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], as)) {
                desc.address_space = static_cast<uint32_t>(as);
                ++i;
            }
        } else if (tag == "air.read") {
            desc.access = NVAIR_ACCESS_READ;
        } else if (tag == "air.write") {
            desc.access = NVAIR_ACCESS_WRITE;
        } else if (tag == "air.read_write") {
            desc.access = NVAIR_ACCESS_READ_WRITE;
        } else if (tag == "air.sample") {
            if (desc.semantic == ArgSemantic::StageInput) {
                desc.interp_loc = InterpLoc::Sample;
            } else {
                desc.access = NVAIR_ACCESS_SAMPLE;
            }
        } else if (tag == "air.center") {
            desc.interp_loc = InterpLoc::Center;
        } else if (tag == "air.centroid") {
            desc.interp_loc = InterpLoc::Centroid;
        } else if (tag == "air.interpolation_function") {
            desc.is_interp_func = true;
        } else if (tag == "air.flat") {
            desc.interp = NVAIR_INTERP_FLAT;
        } else if (tag == "air.no_perspective") {
            desc.interp = NVAIR_INTERP_NOPERSPECTIVE;
        } else if (tag == "air.perspective") {
            desc.interp = NVAIR_INTERP_SMOOTH;
        } else if (tag == "air.arg_type_align_size") {
            uint64_t alignment = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], alignment)) {
                desc.alignment = alignment <= UINT8_MAX ? static_cast<uint32_t>(alignment) : 0u;
                ++i;
            }
        } else if (tag == "air.arg_type_size") {
            uint64_t sz = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], sz)) {
                desc.elem_size = static_cast<uint32_t>(sz);
                ++i;
            }
        } else if (tag == "air.arg_type_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.type_name);
                ++i;
            }
        } else if (tag == "air.arg_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.name);
                ++i;
            }
        } else if (tag == "air.arg_unused") {
            desc.unused = true;
        }
    }
    if (desc.semantic == ArgSemantic::StageInput && has_location_index) {
        desc.user_loc = desc.location_index;
        desc.has_explicit_location = true;
    }
    // AIR encodes [[threadgroup(N)]] arguments as "air.buffer" with address space 3.
    if (desc.semantic == ArgSemantic::Buffer && desc.address_space == 3u) {
        desc.semantic = ArgSemantic::Threadgroup;
    }
}

static void parse_output_tuple(const AirModule &mod, const AirMetadata &tup, uint32_t field_idx, AirOutDesc &desc) {
    desc.field_index = field_idx;
    size_t i = 0;
    while (i < tup.operands.size()) {
        std::string tag;
        if (!md_as_string(mod, tup.operands[i], tag)) {
            ++i;
            continue;
        }
        ++i;

        if (tag == "air.position") {
            desc.semantic = OutSemantic::Position;
        } else if (tag == "air.point_size") {
            desc.semantic = OutSemantic::PointSize;
        } else if (tag == "air.render_target") {
            desc.semantic = OutSemantic::RenderTarget;
            uint64_t rt = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], rt)) {
                desc.index = static_cast<uint32_t>(rt);
                ++i;
            }
            uint64_t bidx = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], bidx)) {
                desc.blend_index = static_cast<uint32_t>(bidx);
                ++i;
            }
        } else if (tag == "air.dual_source_blending") {
            uint64_t bidx = 1;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], bidx)) {
                ++i;
            }
            desc.blend_index = static_cast<uint32_t>(bidx);
        } else if (tag == "air.depth") {
            desc.semantic = OutSemantic::Depth;
        } else if (tag == "air.depth_qualifier") {
            std::string dq;
            if (i < tup.operands.size() && md_as_string(mod, tup.operands[i], dq)) {
                if (dq == "air.greater") {
                    desc.depth_qual = DepthQual::Greater;
                } else if (dq == "air.less") {
                    desc.depth_qual = DepthQual::Less;
                } else {
                    desc.depth_qual = DepthQual::Any;
                }
                ++i;
            }
        } else if (tag == "air.stencil") {
            desc.semantic = OutSemantic::Stencil;
        } else if (tag == "air.sample_mask") {
            desc.semantic = OutSemantic::SampleMask;
        } else if (tag == "air.clip_distance") {
            desc.semantic = OutSemantic::ClipDistance;
            uint64_t cnt = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], cnt) && cnt > 0) {
                desc.array_size = static_cast<uint32_t>(cnt);
                desc.has_explicit_array_size = true;
                ++i;
            }
        } else if (tag == "air.clip_distance_array_size" || tag == "air.cull_distance_array_size") {
            uint64_t cnt = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], cnt) && cnt > 0) {
                desc.array_size = static_cast<uint32_t>(cnt);
                desc.has_explicit_array_size = true;
                ++i;
            }
        } else if (tag == "air.cull_distance") {
            desc.semantic = OutSemantic::CullDistance;
            uint64_t cnt = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], cnt) && cnt > 0) {
                desc.array_size = static_cast<uint32_t>(cnt);
                desc.has_explicit_array_size = true;
                ++i;
            }
        } else if (tag == "air.render_target_array_index") {
            desc.semantic = OutSemantic::Layer;
        } else if (tag == "air.viewport_array_index") {
            desc.semantic = OutSemantic::ViewportIndex;
        } else if (tag == "air.location" || tag == "air.location_index") {
            uint64_t loc = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], loc)) {
                desc.user_loc = static_cast<uint32_t>(loc);
                desc.has_explicit_location = true;
                ++i;
            }
        } else if (tag == "air.vertex_output") {
            desc.semantic = OutSemantic::UserOutput;
            if (i < tup.operands.size()) {
                uint64_t loc = 0;
                std::string aname;
                if (md_as_u64(mod, tup.operands[i], loc)) {
                    desc.user_loc = static_cast<uint32_t>(loc);
                    desc.has_explicit_location = true;
                    ++i;
                } else if (md_as_string(mod, tup.operands[i], aname) && aname.rfind("air.", 0) != 0) {
                    desc.attr_name = aname;
                    ++i;
                }
            }
        } else if (tag == "air.arg_type_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.type_name);
                ++i;
            }
        } else if (tag == "air.arg_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.name);
                ++i;
            }
        }
    }
}

static NVAirStatus parse_stage_entries(const AirModule &mod,
                                       const char *md_key,
                                       NVAirStage stage,
                                       const uint16_t air_ver[3],
                                       const uint16_t metal_ver[3],
                                       bool is_gl_glsl,
                                       std::vector<AirEntryPoint> &out_entries,
                                       std::string &out_err) {
    auto it = mod.named_metadata.find(md_key);
    if (it == mod.named_metadata.end()) {
        return NVAIR_OK;
    }

    for (uint32_t md_id : it->second) {
        const AirMetadata *entry_md = resolve_md_0based(mod, md_id);
        if (!entry_md || entry_md->kind != MdKind::Tuple || entry_md->operands.empty()) {
            continue;
        }
        const uint32_t fn_idx = md_as_function_idx(mod, entry_md->operands[0]);
        if (fn_idx >= mod.functions.size()) {
            continue;
        }

        AirEntryPoint ep;
        ep.stage = stage;
        ep.func_index = fn_idx;
        ep.name = mod.functions[fn_idx].name;
        std::memcpy(ep.air_version, air_ver, sizeof(ep.air_version));
        std::memcpy(ep.metal_version, metal_ver, sizeof(ep.metal_version));

        // Output descriptors (operand 1)
        if (entry_md->operands.size() > 1) {
            const AirMetadata *out_list = resolve_md_1based(mod, entry_md->operands[1]);
            if (out_list && out_list->kind == MdKind::Tuple) {
                const AirFunction &fn = mod.functions[fn_idx];
                const AirType *ret_struct = nullptr;
                if (fn.func_type_id < mod.types.size()) {
                    const AirType &ft = mod.types[fn.func_type_id];
                    if (ft.kind == TypeKind::Function && ft.ret_type < mod.types.size() &&
                        mod.types[ft.ret_type].kind == TypeKind::Struct) {
                        ret_struct = &mod.types[ft.ret_type];
                    }
                }
                std::unordered_set<uint32_t> explicit_out_locs;
                for (uint32_t oi = 0; oi < out_list->operands.size(); ++oi) {
                    const AirMetadata *ot = resolve_md_1based(mod, out_list->operands[oi]);
                    if (!ot || ot->kind != MdKind::Tuple) {
                        continue;
                    }
                    AirOutDesc od;
                    parse_output_tuple(mod, *ot, oi, od);
                    ep.outputs.push_back(std::move(od));
                }
                const bool ret_matches_outputs =
                    (ret_struct != nullptr && ret_struct->fields.size() == ep.outputs.size());
                std::vector<uint32_t> out_leaf_counts(ep.outputs.size(), 1u);
                for (size_t oi = 0; oi < ep.outputs.size(); ++oi) {
                    if (ret_matches_outputs) {
                        out_leaf_counts[oi] = count_agg_leaves(mod, ret_struct->fields[oi]);
                    }
                    const AirOutDesc &od = ep.outputs[oi];
                    if (od.semantic == OutSemantic::UserOutput && od.has_explicit_location) {
                        for (uint32_t k = 0u; k < out_leaf_counts[oi]; ++k) {
                            explicit_out_locs.insert(od.user_loc + k);
                        }
                    }
                }
                uint32_t user_loc_counter = 0;
                for (size_t oi = 0; oi < ep.outputs.size(); ++oi) {
                    auto &od = ep.outputs[oi];
                    if (od.semantic == OutSemantic::UserOutput && !od.has_explicit_location && !od.attr_name.empty()) {
                        const uint32_t nleaves = out_leaf_counts[oi];
                        for (;;) {
                            bool free_span = true;
                            for (uint32_t k = 0u; k < nleaves; ++k) {
                                if (explicit_out_locs.count(user_loc_counter + k)) {
                                    free_span = false;
                                    break;
                                }
                            }
                            if (free_span) {
                                break;
                            }
                            ++user_loc_counter;
                        }
                        od.user_loc = user_loc_counter;
                        user_loc_counter += nleaves;
                    }
                }
            }
        }

        // Input / resource argument descriptors (operand 2)
        if (entry_md->operands.size() > 2) {
            const AirMetadata *in_list = resolve_md_1based(mod, entry_md->operands[2]);
            if (in_list && in_list->kind == MdKind::Tuple) {
                const AirFunction &fn = mod.functions[fn_idx];
                std::unordered_set<uint32_t> explicit_in_locs;
                std::vector<uint32_t> in_leaf_counts;
                for (uint32_t ai = 0; ai < in_list->operands.size(); ++ai) {
                    const AirMetadata *at = resolve_md_1based(mod, in_list->operands[ai]);
                    if (!at || at->kind != MdKind::Tuple) {
                        continue;
                    }
                    AirArgDesc ad;
                    ad.arg_index = ai;
                    parse_arg_tuple(mod, *at, ad, &ep);
                    uint32_t nleaves = 1u;
                    if (ad.arg_index < fn.arg_vals.size()) {
                        const AirValue *av = get_value(mod, &fn, fn.arg_vals[ad.arg_index]);
                        if (av) {
                            if (ad.semantic == ArgSemantic::StageInput) {
                                nleaves = count_agg_leaves(mod, av->type_id);
                            }
                            if (ad.address_space == 0) {
                                ad.address_space = av->addrspace;
                                if (ad.address_space == 0 && av->type_id < mod.types.size()) {
                                    const AirType &at_ty = mod.types[av->type_id];
                                    if (at_ty.kind == TypeKind::Pointer || at_ty.kind == TypeKind::OpaquePointer) {
                                        ad.address_space = at_ty.addrspace;
                                    }
                                }
                            }
                        }
                    }
                    if (ad.semantic == ArgSemantic::StageInput && ad.has_explicit_location) {
                        for (uint32_t k = 0u; k < nleaves; ++k) {
                            explicit_in_locs.insert(ad.user_loc + k);
                        }
                    }
                    if (ad.semantic == ArgSemantic::Buffer && ad.address_space == 3u) {
                        ad.semantic = ArgSemantic::Threadgroup;
                    } else if (ad.semantic == ArgSemantic::Buffer && ad.address_space == 0u) {
                        ad.address_space = 1u;
                    }
                    ep.args.push_back(std::move(ad));
                    in_leaf_counts.push_back(nleaves);
                }
                uint32_t frag_in_loc = 0;
                for (size_t i = 0; i < ep.args.size(); ++i) {
                    auto &ad = ep.args[i];
                    if (ad.semantic == ArgSemantic::StageInput && !ad.has_explicit_location && !ad.attr_name.empty()) {
                        const uint32_t nleaves = in_leaf_counts[i];
                        for (;;) {
                            bool free_span = true;
                            for (uint32_t k = 0u; k < nleaves; ++k) {
                                if (explicit_in_locs.count(frag_in_loc + k)) {
                                    free_span = false;
                                    break;
                                }
                            }
                            if (free_span) {
                                break;
                            }
                            ++frag_in_loc;
                        }
                        ad.user_loc = frag_in_loc;
                        frag_in_loc += nleaves;
                    }
                }

                // Assign collision-free Metal slots and reflection names for GL-AIR uniform/texture/sampler bindings.
                constexpr uint32_t kGlVsUboBase = 18u;
                constexpr uint32_t kGlFsUboBase = 2u;
                // Reserve vertex stream buffer slots 2..17 in vertex shaders so UBOs/TF never collide.
                constexpr uint32_t kGlVsStreamMask = 0x0003FFFCu;
                bool is_gl_tag_air = false;
                uint32_t used_buf_mask = (stage == NVAIR_STAGE_VERTEX) ? kGlVsStreamMask : 0u;
                for (const auto &ad : ep.args) {
                    if (ad.is_gl_default_uniform || ad.is_gl_uniform || ad.is_gl_tf_buffer || ad.has_gl_binding) {
                        is_gl_tag_air = true;
                    }
                    if (ad.semantic == ArgSemantic::Buffer &&
                        !ad.is_gl_default_uniform &&
                        !ad.is_gl_uniform &&
                        !ad.is_gl_tf_buffer &&
                        ad.location_index < NV_ROOT_CBUF_MAX_BUFFERS) {
                        used_buf_mask |= (1u << ad.location_index);
                    }
                }
                const std::string gl_prefix = (stage == NVAIR_STAGE_VERTEX)     ? "vs_"
                                              : (stage == NVAIR_STAGE_FRAGMENT) ? "fs_"
                                                                                : "";
                if (is_gl_tag_air) {
                    const uint32_t ubo_start = (stage == NVAIR_STAGE_VERTEX) ? kGlVsUboBase : kGlFsUboBase;
                    auto alloc_buf_slot = [&](uint32_t pref) -> uint32_t {
                        if (pref < NV_ROOT_CBUF_MAX_BUFFERS && (used_buf_mask & (1u << pref)) == 0u) {
                            used_buf_mask |= (1u << pref);
                            return pref;
                        }
                        for (uint32_t s = ubo_start; s < NV_ROOT_CBUF_MAX_BUFFERS; ++s) {
                            if ((used_buf_mask & (1u << s)) == 0u) {
                                used_buf_mask |= (1u << s);
                                return s;
                            }
                        }
                        // Fallback to slot 1 only (never slot 0 default UBO and never VS stream slots 2..17).
                        if ((used_buf_mask & (1u << 1u)) == 0u) {
                            used_buf_mask |= (1u << 1u);
                            return 1u;
                        }
                        return kInvalidId;
                    };
                    uint32_t next_tf_idx = 0u;
                    for (auto &ad : ep.args) {
                        if (ad.is_gl_default_uniform) {
                            const uint32_t slot = alloc_buf_slot(0u);
                            if (slot == kInvalidId) {
                                out_err = "GL-AIR default uniform buffer slot exhausted";
                                return NVAIR_ERR_UNSUPPORTED_IR;
                            }
                            ad.location_index = slot;
                            ad.name = gl_prefix + "uniform_buffer";
                        } else if (ad.is_gl_uniform) {
                            const uint32_t slot = alloc_buf_slot(ubo_start);
                            if (slot == kInvalidId) {
                                out_err = "GL-AIR uniform buffer slots exhausted";
                                return NVAIR_ERR_UNSUPPORTED_IR;
                            }
                            ad.location_index = slot;
                            ad.name = gl_prefix + "ubo_" + std::to_string(ad.gl_binding);
                        } else if (ad.is_gl_tf_buffer) {
                            const uint32_t slot = alloc_buf_slot(ubo_start);
                            if (slot == kInvalidId) {
                                out_err = "GL-AIR transform feedback buffer slots exhausted";
                                return NVAIR_ERR_UNSUPPORTED_IR;
                            }
                            const uint32_t tf_idx = ad.has_gl_binding ? ad.gl_binding : next_tf_idx++;
                            if (tf_idx >= next_tf_idx) {
                                next_tf_idx = tf_idx + 1u;
                            }
                            ad.location_index = slot;
                            ad.name = "tf_buffer_" + std::to_string(tf_idx);
                        } else if (ad.semantic == ArgSemantic::Texture) {
                            const uint32_t unit = ad.has_gl_binding ? ad.gl_binding : ad.location_index;
                            ad.name = gl_prefix + "tex_" + std::to_string(unit);
                        } else if (ad.semantic == ArgSemantic::Sampler) {
                            const uint32_t unit = ad.has_gl_binding ? ad.gl_binding : ad.location_index;
                            ad.name = gl_prefix + "smp_" + std::to_string(unit);
                        }
                    }
                }
                if (is_gl_glsl) {
                    // GLSL core AIR pre-assigns location_index without air.arg_name (0 = default UBO, VS 18+ / FS 2+ =
                    // UBOs).
                    for (auto &ad : ep.args) {
                        if (!ad.name.empty()) {
                            continue;
                        }
                        if (ad.semantic == ArgSemantic::Buffer) {
                            if (ad.location_index == 0u) {
                                ad.name = gl_prefix + "uniform_buffer";
                            } else if (stage == NVAIR_STAGE_VERTEX && ad.location_index >= kGlVsUboBase) {
                                ad.name = "vs_ubo_" + std::to_string(ad.location_index - kGlVsUboBase);
                            } else if (stage == NVAIR_STAGE_FRAGMENT && ad.location_index >= kGlFsUboBase) {
                                ad.name = "fs_ubo_" + std::to_string(ad.location_index - kGlFsUboBase);
                            }
                        } else if (ad.semantic == ArgSemantic::Texture) {
                            ad.name = gl_prefix + "tex_" + std::to_string(ad.location_index);
                        } else if (ad.semantic == ArgSemantic::Sampler) {
                            ad.name = gl_prefix + "smp_" + std::to_string(ad.location_index);
                        }
                    }
                }
            }
        }

        // Optional stage attributes (operand 3+: threadgroup size, early_fragment_tests, mesh limits)
        for (size_t k = 3; k < entry_md->operands.size(); ++k) {
            const AirMetadata *extra = resolve_md_1based(mod, entry_md->operands[k]);
            if (!extra || extra->kind != MdKind::Tuple || extra->operands.empty()) {
                continue;
            }
            std::string tag;
            if (!md_as_string(mod, extra->operands[0], tag)) {
                continue;
            }
            if (stage == NVAIR_STAGE_COMPUTE &&
                (tag == "air.max_work_group_size" || tag == "air.max_total_threads_per_threadgroup")) {
                uint64_t n = 0;
                if (extra->operands.size() != 2 ||
                    !md_as_u64(mod, extra->operands[1], n) ||
                    !n ||
                    n > 1024 ||
                    (ep.max_threads_per_threadgroup && n != ep.max_threads_per_threadgroup)) {
                    out_err = "Invalid compute threadgroup limit";
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                ep.max_threads_per_threadgroup = static_cast<uint16_t>(n);
            } else if (tag == "air.max_total_threads_per_threadgroup" && extra->operands.size() >= 2) {
                uint64_t n = 0;
                if (md_as_u64(mod, extra->operands[1], n) && n > 0 && n <= 1024) {
                    ep.workgroup_size[0] = static_cast<uint16_t>(n);
                    ep.workgroup_size[1] = 1;
                    ep.workgroup_size[2] = 1;
                    ep.has_fixed_workgroup_size = true;
                }
            } else if (tag == "air.threads_per_threadgroup" ||
                       tag == "reqd_work_group_size" ||
                       tag == "air.work_group_size") {
                uint64_t x = 1, y = 1, z = 1;
                const bool parsed = extra->operands.size() >= 4 &&
                                    md_as_u64(mod, extra->operands[1], x) &&
                                    md_as_u64(mod, extra->operands[2], y) &&
                                    md_as_u64(mod, extra->operands[3], z);
                if (stage == NVAIR_STAGE_COMPUTE &&
                    (!parsed ||
                     !nvair_workgroup_threads(x, y, z) ||
                     (ep.has_fixed_workgroup_size &&
                      (x != ep.workgroup_size[0] || y != ep.workgroup_size[1] || z != ep.workgroup_size[2])))) {
                    out_err = "Invalid required compute threadgroup size";
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                if (parsed) {
                    ep.workgroup_size[0] = static_cast<uint16_t>(x > 0 ? x : 1);
                    ep.workgroup_size[1] = static_cast<uint16_t>(y > 0 ? y : 1);
                    ep.workgroup_size[2] = static_cast<uint16_t>(z > 0 ? z : 1);
                    ep.has_fixed_workgroup_size = true;
                }
            } else if (tag == "air.early_fragment_tests") {
                ep.early_fragment_tests = true;
            } else if (tag == "air.max_vertex_count" && extra->operands.size() >= 2) {
                uint64_t v = 0;
                if (md_as_u64(mod, extra->operands[1], v)) {
                    ep.max_vertices = static_cast<uint16_t>(v);
                }
            } else if (tag == "air.max_primitive_count" && extra->operands.size() >= 2) {
                uint64_t p = 0;
                if (md_as_u64(mod, extra->operands[1], p)) {
                    ep.max_primitives = static_cast<uint16_t>(p);
                }
            }
        }

        out_entries.push_back(std::move(ep));
    }
    return NVAIR_OK;
}

NVAirStatus decode_air_entry_points(const AirModule &mod,
                                    std::vector<AirEntryPoint> &out_entries,
                                    std::string &out_err) {
    out_entries.clear();

    uint16_t air_ver[3] {2, 4, 0};
    uint16_t metal_ver[3] {2, 4, 0};

    auto vit = mod.named_metadata.find("air.version");
    if (vit != mod.named_metadata.end() && !vit->second.empty()) {
        const AirMetadata *vm = resolve_md_0based(mod, vit->second[0]);
        if (vm && vm->kind == MdKind::Tuple) {
            for (size_t i = 0; i < 3 && i < vm->operands.size(); ++i) {
                uint64_t n = 0;
                if (md_as_u64(mod, vm->operands[i], n)) {
                    air_ver[i] = static_cast<uint16_t>(n);
                }
            }
        }
    }

    bool is_gl_glsl = false;
    auto lit = mod.named_metadata.find("air.language_version");
    if (lit != mod.named_metadata.end() && !lit->second.empty()) {
        const AirMetadata *lm = resolve_md_0based(mod, lit->second[0]);
        if (lm && lm->kind == MdKind::Tuple) {
            size_t base = 0;
            std::string lang;
            if (!lm->operands.empty() && md_as_string(mod, lm->operands[0], lang)) {
                base = 1;
                if (lang.rfind("OpenGL", 0) == 0) {
                    is_gl_glsl = true;
                }
            }
            for (size_t i = 0; i < 3 && (base + i) < lm->operands.size(); ++i) {
                uint64_t n = 0;
                if (md_as_u64(mod, lm->operands[base + i], n)) {
                    metal_ver[i] = static_cast<uint16_t>(n);
                }
            }
        }
    }

    NVAirStatus st = parse_stage_entries(
        mod, "air.vertex", NVAIR_STAGE_VERTEX, air_ver, metal_ver, is_gl_glsl, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }
    st = parse_stage_entries(
        mod, "air.fragment", NVAIR_STAGE_FRAGMENT, air_ver, metal_ver, is_gl_glsl, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }
    st = parse_stage_entries(
        mod, "air.kernel", NVAIR_STAGE_COMPUTE, air_ver, metal_ver, is_gl_glsl, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }
    st = parse_stage_entries(mod, "air.mesh", NVAIR_STAGE_MESH, air_ver, metal_ver, is_gl_glsl, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }
    st = parse_stage_entries(
        mod, "air.object", NVAIR_STAGE_OBJECT, air_ver, metal_ver, is_gl_glsl, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }

    // Decode !air.function_constants: { global_ptr, type_str, name_str, index, optional } or { global_ptr, index }.
    auto fcit = mod.named_metadata.find("air.function_constants");
    if (fcit != mod.named_metadata.end()) {
        auto &mut_mod = const_cast<AirModule &>(mod);
        for (uint32_t md_id : fcit->second) {
            const AirMetadata *fcm = resolve_md_0based(mod, md_id);
            if (!fcm || fcm->kind != MdKind::Tuple || fcm->operands.size() < 2) {
                continue;
            }
            const AirMetadata *gv_md = resolve_md_1based(mod, fcm->operands[0]);
            if (!gv_md || gv_md->kind != MdKind::Value) {
                continue;
            }
            uint64_t fc_index = 0;
            bool got_index = false;
            if (fcm->operands.size() >= 4 && md_as_u64(mod, fcm->operands[3], fc_index)) {
                got_index = true;
                std::string fc_name;
                if (md_as_string(mod, fcm->operands[2], fc_name) && !fc_name.empty()) {
                    mut_mod.func_const_names[gv_md->value_id] = fc_name;
                }
            } else if (md_as_u64(mod, fcm->operands[1], fc_index)) {
                got_index = true;
            }
            if (got_index) {
                mut_mod.func_const_globals[gv_md->value_id] = static_cast<uint32_t>(fc_index);
            }
        }
    }

    if (out_entries.empty()) {
        // Fallback: expose non-declaration functions if raw LLVM bitcode lacks !air.* metadata.
        for (uint32_t i = 0; i < mod.functions.size(); ++i) {
            if (!mod.functions[i].is_declaration) {
                AirEntryPoint ep;
                ep.stage = NVAIR_STAGE_COMPUTE;
                ep.func_index = i;
                ep.name = mod.functions[i].name;
                std::memcpy(ep.air_version, air_ver, sizeof(ep.air_version));
                std::memcpy(ep.metal_version, metal_ver, sizeof(ep.metal_version));
                out_entries.push_back(std::move(ep));
            }
        }
    }

    if (out_entries.empty()) {
        out_err = "no shader entry points found in AIR bitcode";
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }
    return NVAIR_OK;
}

static uint32_t count_struct_info_slots(const AirModule &mod, uint32_t struct_md_1based, int depth);

static uint32_t count_leaf_tuple_slots(const AirModule &mod, const AirMetadata &leaf, uint64_t outer_array_len) {
    uint64_t loc_arr = 1;
    for (size_t i = 0; i < leaf.operands.size(); ++i) {
        std::string tag;
        if (md_as_string(mod, leaf.operands[i], tag) && tag == "air.location_index") {
            if (i + 2 < leaf.operands.size()) {
                uint64_t arr = 1;
                if (md_as_u64(mod, leaf.operands[i + 2], arr) && arr > 0) {
                    loc_arr = arr;
                }
            }
            break;
        }
    }
    uint64_t count = outer_array_len > 0 ? outer_array_len : loc_arr;
    return static_cast<uint32_t>(count > 0 ? count : 1);
}

static uint32_t count_struct_info_slots(const AirModule &mod, uint32_t struct_md_1based, int depth) {
    if (depth > 16) {
        return 0;
    }
    const AirMetadata *tup = resolve_md_1based(mod, struct_md_1based);
    if (!tup || tup->kind != MdKind::Tuple) {
        return 0;
    }
    uint32_t total = 0;
    uint32_t pending_sub = 0;
    size_t i = 0;
    while (i < tup->operands.size()) {
        std::string tag;
        if (md_as_string(mod, tup->operands[i], tag) && tag == "air.struct_type_info" && i + 1 < tup->operands.size()) {
            pending_sub = tup->operands[i + 1];
            i += 2;
            continue;
        }
        uint64_t off = 0, sz = 0, arr_len = 0;
        if (i + 4 >= tup->operands.size() ||
            !md_as_u64(mod, tup->operands[i], off) ||
            !md_as_u64(mod, tup->operands[i + 1], sz) ||
            !md_as_u64(mod, tup->operands[i + 2], arr_len)) {
            ++i;
            pending_sub = 0;
            continue;
        }
        (void)off;
        (void)sz;
        i += 5;
        if (i + 1 < tup->operands.size() &&
            md_as_string(mod, tup->operands[i], tag) &&
            tag == "air.indirect_argument") {
            uint32_t arg_op = tup->operands[i + 1];
            i += 2;
            const AirMetadata *am = resolve_md_1based(mod, arg_op);
            if (pending_sub != 0) {
                uint32_t sub_cnt = count_struct_info_slots(mod, pending_sub, depth + 1);
                if (sub_cnt == 0) {
                    sub_cnt = 1;
                }
                total += static_cast<uint32_t>(arr_len > 0 ? arr_len * sub_cnt : sub_cnt);
            } else if (am && am->kind == MdKind::Tuple) {
                total += count_leaf_tuple_slots(mod, *am, arr_len);
            } else {
                total += static_cast<uint32_t>(arr_len > 0 ? arr_len : 1);
            }
        }
        pending_sub = 0;
    }
    return total;
}

struct ArgBufBuildState {
    std::vector<NVAirArgBufferLayout> layouts;
    std::vector<std::vector<NVAirArgBufferSlot>> per_layout_slots;
};

static int32_t build_layout_from_struct_info(const AirModule &mod,
                                             uint32_t struct_md_1based,
                                             uint32_t declared_size,
                                             uint32_t declared_align,
                                             ArgBufBuildState &st,
                                             int depth);

static void parse_struct_info_into(const AirModule &mod,
                                   uint32_t struct_md_1based,
                                   uint32_t base_off,
                                   uint32_t base_arg,
                                   uint32_t layout_idx,
                                   ArgBufBuildState &st,
                                   uint32_t &io_max_end,
                                   uint32_t &io_max_align,
                                   int depth) {
    if (depth > 16) {
        return;
    }
    const AirMetadata *tup = resolve_md_1based(mod, struct_md_1based);
    if (!tup || tup->kind != MdKind::Tuple) {
        return;
    }
    uint32_t pending_sub = 0;
    size_t i = 0;
    while (i < tup->operands.size()) {
        std::string tag;
        if (md_as_string(mod, tup->operands[i], tag) && tag == "air.struct_type_info" && i + 1 < tup->operands.size()) {
            pending_sub = tup->operands[i + 1];
            i += 2;
            continue;
        }
        uint64_t off = 0, sz = 0, arr_len = 0;
        if (i + 4 >= tup->operands.size() ||
            !md_as_u64(mod, tup->operands[i], off) ||
            !md_as_u64(mod, tup->operands[i + 1], sz) ||
            !md_as_u64(mod, tup->operands[i + 2], arr_len)) {
            ++i;
            pending_sub = 0;
            continue;
        }
        i += 5;

        const uint32_t field_off = base_off + static_cast<uint32_t>(off);
        const uint32_t elem_sz = static_cast<uint32_t>(sz ? sz : 8);
        const uint32_t span = static_cast<uint32_t>(arr_len > 0 ? arr_len * elem_sz : elem_sz);
        if (field_off + span > io_max_end) {
            io_max_end = field_off + span;
        }

        if (i + 1 < tup->operands.size() &&
            md_as_string(mod, tup->operands[i], tag) &&
            tag == "air.indirect_argument") {
            uint32_t arg_op = tup->operands[i + 1];
            i += 2;
            const AirMetadata *am = resolve_md_1based(mod, arg_op);
            if (pending_sub != 0) {
                uint64_t rel_arg = 0;
                uint32_t sub_base_arg = base_arg;
                if (md_as_u64(mod, arg_op, rel_arg)) {
                    sub_base_arg = base_arg + static_cast<uint32_t>(rel_arg);
                }
                if (arr_len > 0) {
                    uint32_t arg_stride = count_struct_info_slots(mod, pending_sub, depth + 1);
                    if (arg_stride == 0) {
                        arg_stride = 1;
                    }
                    for (uint64_t k = 0; k < arr_len; ++k) {
                        parse_struct_info_into(mod,
                                               pending_sub,
                                               field_off + static_cast<uint32_t>(k * elem_sz),
                                               sub_base_arg + static_cast<uint32_t>(k * arg_stride),
                                               layout_idx,
                                               st,
                                               io_max_end,
                                               io_max_align,
                                               depth + 1);
                    }
                } else {
                    parse_struct_info_into(
                        mod, pending_sub, field_off, sub_base_arg, layout_idx, st, io_max_end, io_max_align, depth + 1);
                }
            } else if (am && am->kind == MdKind::Tuple) {
                NVAirArgSlotKind kind = NVAIR_ARG_SLOT_CONSTANT;
                uint32_t loc_idx = 0;
                uint32_t loc_arr = 1;
                uint32_t nested_struct_md = 0;
                uint32_t nested_decl_size = 0;
                uint32_t nested_decl_align = 8;

                for (size_t j = 0; j < am->operands.size(); ++j) {
                    std::string ltag;
                    if (!md_as_string(mod, am->operands[j], ltag)) {
                        continue;
                    }
                    if (ltag == "air.indirect_constant") {
                        kind = NVAIR_ARG_SLOT_CONSTANT;
                    } else if (ltag == "air.buffer") {
                        kind = NVAIR_ARG_SLOT_BUFFER;
                    } else if (ltag == "air.indirect_buffer") {
                        kind = NVAIR_ARG_SLOT_INDIRECT_BUFFER;
                    } else if (ltag == "air.texture") {
                        kind = NVAIR_ARG_SLOT_TEXTURE;
                    } else if (ltag == "air.sampler") {
                        kind = NVAIR_ARG_SLOT_SAMPLER;
                    } else if (ltag == "air.indirect_command_buffer" || ltag == "air.command_buffer") {
                        kind = NVAIR_ARG_SLOT_ICB;
                    } else if (ltag == "air.render_pipeline" || ltag == "air.render_pipeline_state") {
                        kind = NVAIR_ARG_SLOT_RENDER_PIPELINE;
                    } else if (ltag == "air.compute_pipeline" || ltag == "air.compute_pipeline_state") {
                        kind = NVAIR_ARG_SLOT_COMPUTE_PIPELINE;
                    } else if (ltag == "air.visible_function_table") {
                        kind = NVAIR_ARG_SLOT_VISIBLE_FUNC_TABLE;
                    } else if (ltag == "air.intersection_function_table") {
                        kind = NVAIR_ARG_SLOT_INTERSECTION_FUNC_TABLE;
                    } else if (ltag == "air.location_index") {
                        uint64_t v = 0;
                        if (j + 1 < am->operands.size() && md_as_u64(mod, am->operands[j + 1], v)) {
                            loc_idx = static_cast<uint32_t>(v);
                        }
                        if (j + 2 < am->operands.size() && md_as_u64(mod, am->operands[j + 2], v) && v > 0) {
                            loc_arr = static_cast<uint32_t>(v);
                        }
                    } else if (ltag == "air.struct_type_info" && j + 1 < am->operands.size()) {
                        nested_struct_md = am->operands[j + 1];
                    } else if (ltag == "air.arg_type_size" && j + 1 < am->operands.size()) {
                        uint64_t v = 0;
                        if (md_as_u64(mod, am->operands[j + 1], v)) {
                            nested_decl_size = static_cast<uint32_t>(v);
                        }
                    } else if (ltag == "air.arg_type_align_size" && j + 1 < am->operands.size()) {
                        uint64_t v = 0;
                        if (md_as_u64(mod, am->operands[j + 1], v) && v > 0) {
                            nested_decl_align = static_cast<uint32_t>(v);
                        }
                    }
                }

                int32_t nested_idx = -1;
                if (nested_struct_md != 0) {
                    nested_idx = build_layout_from_struct_info(
                        mod, nested_struct_md, nested_decl_size, nested_decl_align, st, depth + 1);
                }

                if (kind != NVAIR_ARG_SLOT_CONSTANT && io_max_align < 8u) {
                    io_max_align = 8u;
                }
                const uint32_t count = static_cast<uint32_t>(arr_len > 0 ? arr_len : loc_arr);
                for (uint32_t k = 0; k < count; ++k) {
                    NVAirArgBufferSlot slot {};
                    slot.arg_index = base_arg + loc_idx + k;
                    slot.byte_offset = field_off + k * elem_sz;
                    slot.byte_size = elem_sz;
                    slot.kind = kind;
                    slot.nested_layout_index = nested_idx;
                    st.per_layout_slots[layout_idx].push_back(slot);
                }
            }
        }
        pending_sub = 0;
    }
}

static int32_t build_layout_from_struct_info(const AirModule &mod,
                                             uint32_t struct_md_1based,
                                             uint32_t declared_size,
                                             uint32_t declared_align,
                                             ArgBufBuildState &st,
                                             int depth) {
    const uint32_t idx = static_cast<uint32_t>(st.layouts.size());
    st.layouts.push_back(NVAirArgBufferLayout {});
    st.per_layout_slots.emplace_back();

    uint32_t max_end = declared_size;
    uint32_t max_align = declared_align > 8u ? declared_align : 8u;
    parse_struct_info_into(mod, struct_md_1based, 0, 0, idx, st, max_end, max_align, depth);

    uint32_t encoded = max_end ? ((max_end + max_align - 1u) & ~(max_align - 1u)) : max_align;
    st.layouts[idx].encoded_length = encoded;
    st.layouts[idx].alignment = max_align;
    return static_cast<int32_t>(idx);
}

NVAirStatus reflect_air_arg_buffer(const AirModule &mod,
                                   const char *entry_name,
                                   uint32_t buffer_index,
                                   std::vector<NVAirArgBufferLayout> &out_layouts,
                                   std::vector<NVAirArgBufferSlot> &out_slots) {
    out_layouts.clear();
    out_slots.clear();

    static const char *const kStageKeys[] {"air.kernel", "air.vertex", "air.fragment", "air.mesh", "air.object"};

    const AirMetadata *matched_arg = nullptr;
    for (const char *key : kStageKeys) {
        auto it = mod.named_metadata.find(key);
        if (it == mod.named_metadata.end()) {
            continue;
        }
        for (uint32_t md_id : it->second) {
            const AirMetadata *entry_md = resolve_md_0based(mod, md_id);
            if (!entry_md || entry_md->kind != MdKind::Tuple || entry_md->operands.size() <= 2) {
                continue;
            }
            const uint32_t fn_idx = md_as_function_idx(mod, entry_md->operands[0]);
            if (fn_idx >= mod.functions.size()) {
                continue;
            }
            if (entry_name && entry_name[0] != '\0' && mod.functions[fn_idx].name != entry_name) {
                continue;
            }
            const AirMetadata *in_list = resolve_md_1based(mod, entry_md->operands[2]);
            if (!in_list || in_list->kind != MdKind::Tuple) {
                continue;
            }
            for (uint32_t arg_ref : in_list->operands) {
                const AirMetadata *at = resolve_md_1based(mod, arg_ref);
                if (!at || at->kind != MdKind::Tuple) {
                    continue;
                }
                bool is_buf = false;
                uint32_t loc = UINT32_MAX;
                for (size_t i = 0; i < at->operands.size(); ++i) {
                    std::string tag;
                    if (!md_as_string(mod, at->operands[i], tag)) {
                        continue;
                    }
                    if (tag == "air.indirect_buffer" || tag == "air.buffer") {
                        is_buf = true;
                    } else if (tag == "air.location_index" && i + 1 < at->operands.size()) {
                        uint64_t v = 0;
                        if (md_as_u64(mod, at->operands[i + 1], v)) {
                            loc = static_cast<uint32_t>(v);
                        }
                    }
                }
                if (is_buf && loc == buffer_index) {
                    matched_arg = at;
                    break;
                }
            }
            if (matched_arg) {
                break;
            }
        }
        if (matched_arg) {
            break;
        }
    }

    if (!matched_arg) {
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }

    uint32_t struct_md = 0;
    uint32_t decl_size = 0;
    uint32_t decl_align = 8;
    for (size_t i = 0; i < matched_arg->operands.size(); ++i) {
        std::string tag;
        if (!md_as_string(mod, matched_arg->operands[i], tag)) {
            continue;
        }
        if (tag == "air.struct_type_info" && i + 1 < matched_arg->operands.size()) {
            struct_md = matched_arg->operands[i + 1];
        } else if ((tag == "air.buffer_size" || tag == "air.arg_type_size") && i + 1 < matched_arg->operands.size()) {
            uint64_t v = 0;
            if (md_as_u64(mod, matched_arg->operands[i + 1], v) && v > decl_size) {
                decl_size = static_cast<uint32_t>(v);
            }
        } else if (tag == "air.arg_type_align_size" && i + 1 < matched_arg->operands.size()) {
            uint64_t v = 0;
            if (md_as_u64(mod, matched_arg->operands[i + 1], v) && v > decl_align) {
                decl_align = static_cast<uint32_t>(v);
            }
        }
    }

    if (struct_md == 0) {
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }

    ArgBufBuildState st;
    build_layout_from_struct_info(mod, struct_md, decl_size, decl_align, st, 0);

    out_layouts = std::move(st.layouts);
    for (size_t li = 0; li < out_layouts.size(); ++li) {
        out_layouts[li].first_slot = static_cast<uint32_t>(out_slots.size());
        out_layouts[li].num_slots = static_cast<uint32_t>(st.per_layout_slots[li].size());
        out_slots.insert(out_slots.end(), st.per_layout_slots[li].begin(), st.per_layout_slots[li].end());
    }
    return NVAIR_OK;
}

}
