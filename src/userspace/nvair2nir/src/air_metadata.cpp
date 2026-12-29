//
// air_metadata.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvair_internal.hpp"

#include "compiler/shader_enums.h"

#include <cstring>
#include <string_view>
#include <unordered_set>

namespace nvair {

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

static uint32_t predicate_global(const AirModule &mod, const AirMetadata &tuple, size_t &i) {
    if (i < tuple.operands.size()) {
        const auto *predicate = resolve_md_1based(mod, tuple.operands[i++]);
        if (predicate && predicate->kind == MdKind::Tuple && !predicate->operands.empty()) {
            const auto *value = resolve_md_1based(mod, predicate->operands.front());
            if (value && value->kind == MdKind::Value)
                return value->value_id;
        }
    }
    return kInvalidId;
}

static void parse_target(const AirModule &mod, const AirMetadata &tuple, size_t &i, uint32_t &slot, uint32_t &global) {
    slot = kInvalidId;
    if (i >= tuple.operands.size())
        return;
    const auto id = tuple.operands[i++];
    uint64_t v;
    if (md_as_u64(mod, id, v)) {
        if (v <= UINT32_MAX)
            slot = static_cast<uint32_t>(v);
    } else if (const auto *value = resolve_md_1based(mod, id); value && value->kind == MdKind::Value)
        global = value->value_id;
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

static bool has_raster_order_group(const AirModule &mod, uint32_t struct_info) {
    std::vector<uint32_t> pending {struct_info};
    std::unordered_set<uint32_t> visited;
    while (!pending.empty()) {
        const auto ref = pending.back();
        pending.pop_back();
        const auto *node = resolve_md_1based(mod, ref);
        if (!node)
            continue;
        if (node->kind == MdKind::String && node->str == "air.raster_order_group")
            return true;
        if (node->kind == MdKind::Tuple && visited.insert(ref).second)
            pending.insert(pending.end(), node->operands.begin(), node->operands.end());
    }
    return false;
}

struct ResourceTag {
    std::string_view name;
    NVAirBindingKind binding;
    NVAirArgSlotKind slot;
};

static const ResourceTag *resource_tag(std::string_view name) {
    static constexpr ResourceTag tags[] {
        {"air.indirect_buffer", NVAIR_BINDING_INDIRECT_BUFFER, NVAIR_ARG_SLOT_INDIRECT_BUFFER},
        {"air.visible_function_table", NVAIR_BINDING_VISIBLE_FUNCTION_TABLE, NVAIR_ARG_SLOT_VISIBLE_FUNC_TABLE},
        {"air.intersection_function_table",
         NVAIR_BINDING_INTERSECTION_FUNCTION_TABLE,
         NVAIR_ARG_SLOT_INTERSECTION_FUNC_TABLE},
        {"air.primitive_acceleration_structure",
         NVAIR_BINDING_PRIMITIVE_ACCELERATION_STRUCTURE,
         NVAIR_ARG_SLOT_PRIMITIVE_ACCELERATION_STRUCTURE},
        {"air.instance_acceleration_structure",
         NVAIR_BINDING_INSTANCE_ACCELERATION_STRUCTURE,
         NVAIR_ARG_SLOT_INSTANCE_ACCELERATION_STRUCTURE},
    };
    for (const auto &tag : tags)
        if (tag.name == name)
            return &tag;
    return nullptr;
}

static bool parse_arg_tuple(const AirModule &mod, const AirMetadata &tup, AirArgDesc &desc, AirEntryPoint *ep) {
    if (tup.operands.empty()) {
        return true;
    }
    uint64_t idx = 0;
    size_t i = 0;
    if (md_as_u64(mod, tup.operands[0], idx)) {
        desc.arg_index = static_cast<uint32_t>(idx);
        i = 1;
    }

    bool has_alignment = false;
    bool has_location_index = false;
    bool exceeds_varying_range = false;
    while (i < tup.operands.size()) {
        std::string tag;
        if (!md_as_string(mod, tup.operands[i], tag)) {
            ++i;
            continue;
        }
        ++i;

        if (tag == "air.function_constant") {
            desc.predicate = predicate_global(mod, tup, i);
        } else if (tag == "air.raster_order_group") {
            desc.raster_order_group = true;
        } else if (tag == "air.struct_type_info") {
            if (i >= tup.operands.size())
                return false;
            desc.has_structure = true;
            if (ep && ep->stage == NVAIR_STAGE_FRAGMENT)
                desc.raster_order_group |= has_raster_order_group(mod, tup.operands[i]);
            ++i;
        } else if (tag == "air.render_target") {
            desc.semantic = ArgSemantic::Framebuffer;
            parse_target(mod, tup, i, desc.location_index, desc.location_global_val);
            has_location_index = true;
        } else if (const auto *resource = resource_tag(tag)) {
            desc.semantic = ArgSemantic::ResourceHandle;
            desc.binding_kind = resource->binding;
        } else if (tag == "air.buffer") {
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
                    if (loc >= MAX_VARYING)
                        return false;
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
        } else if (tag == "air.patch_control_point_input") {
            if (!ep || !ep->control_point_fields.empty())
                return false;
            desc.semantic = ArgSemantic::PatchControlPoints;
            for (; i < tup.operands.size(); ++i) {
                const auto *field = resolve_md_1based(mod, tup.operands[i]);
                if (!field || field->kind != MdKind::Tuple || field->operands.empty())
                    return false;
                std::string key;
                if (md_as_string(mod, field->operands[0], key) && key == "air.patch_control_point_function")
                    continue;
                AirArgDesc attr;
                if (!parse_arg_tuple(mod, *field, attr, nullptr) || !attr.has_location)
                    return false;
                ep->control_point_fields.push_back(std::move(attr));
            }
        } else if (tag == "air.stage_in") {
            desc.semantic = ArgSemantic::ComputeInput;
        } else if (tag == "air.patch_input") {
            desc.semantic = ArgSemantic::PatchInput;
        } else if (tag == "air.patch_id") {
            desc.semantic = ArgSemantic::PatchId;
        } else if (tag == "air.position_in_patch") {
            desc.semantic = ArgSemantic::PatchPosition;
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
        } else if (tag == "air.origin") {
            desc.semantic = ArgSemantic::RayOrigin;
        } else if (tag == "air.direction") {
            desc.semantic = ArgSemantic::RayDirection;
        } else if (tag == "air.world_space_origin") {
            desc.semantic = ArgSemantic::WorldSpaceOrigin;
        } else if (tag == "air.world_space_direction") {
            desc.semantic = ArgSemantic::WorldSpaceDirection;
        } else if (tag == "air.world_to_object_transform") {
            desc.semantic = ArgSemantic::WorldToObjectTransform;
        } else if (tag == "air.object_to_world_transform") {
            desc.semantic = ArgSemantic::ObjectToWorldTransform;
        } else if (tag == "air.opaque_primitive") {
            desc.semantic = ArgSemantic::OpaquePrimitive;
        } else if (tag == "air.min_distance") {
            desc.semantic = ArgSemantic::MinDistance;
        } else if (tag == "air.max_distance") {
            desc.semantic = ArgSemantic::MaxDistance;
        } else if (tag == "air.distance") {
            desc.semantic = ArgSemantic::Distance;
        } else if (tag == "air.geometry_id") {
            desc.semantic = ArgSemantic::GeometryId;
        } else if (tag == "air.geometry_intersection_function_table_offset") {
            desc.semantic = ArgSemantic::GeometryTableOffset;
        } else if (tag == "air.instance_intersection_function_table_offset") {
            desc.semantic = ArgSemantic::InstanceTableOffset;
        } else if (tag == "air.user_instance_id") {
            desc.semantic = ArgSemantic::UserInstanceId;
        } else if (tag == "air.primitive_data") {
            desc.semantic = ArgSemantic::PrimitiveData;
        } else if (tag == "air.point_coord") {
            desc.semantic = ArgSemantic::PointCoord;
        } else if (tag == "air.barycentric_coord") {
            desc.semantic = ArgSemantic::BarycentricCoord;
        } else if (tag == "air.render_target_array_index") {
            desc.semantic = ArgSemantic::Layer;
        } else if (tag == "air.viewport_array_index") {
            desc.semantic = ArgSemantic::ViewportIndex;
        } else if (tag == "air.buffer_size") {
            uint64_t sz = 0;
            if (i >= tup.operands.size() || !md_as_u64(mod, tup.operands[i++], sz))
                return false;
            if (sz > UINT32_MAX)
                return false;
            desc.buffer_size = static_cast<uint32_t>(sz);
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
                exceeds_varying_range |= loc >= MAX_VARYING;
                desc.location_index = loc > UINT32_MAX ? kInvalidId : static_cast<uint32_t>(loc);
                has_location_index = true;
                ++i;
            }
        } else if (tag == "air.location_index") {
            uint64_t loc = 0, arr = 1;
            if (i < tup.operands.size()) {
                if (md_as_u64(mod, tup.operands[i], loc)) {
                    exceeds_varying_range |= loc >= MAX_VARYING;
                    desc.location_index = loc > UINT32_MAX ? kInvalidId : static_cast<uint32_t>(loc);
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
                    desc.array_size = arr > UINT32_MAX ? kInvalidId : static_cast<uint32_t>(arr);
                    ++i;
                } else {
                    const AirMetadata *am = resolve_md_1based(mod, tup.operands[i]);
                    if (am && am->kind == MdKind::Value) {
                        desc.array_size = 0;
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
            desc.declared_read = true;
            desc.access = NVAIR_ACCESS_READ;
        } else if (tag == "air.write") {
            desc.access = NVAIR_ACCESS_WRITE;
        } else if (tag == "air.read_write") {
            desc.access = NVAIR_ACCESS_READ_WRITE;
        } else if (tag == "air.sample") {
            if (desc.semantic == ArgSemantic::StageInput || desc.semantic == ArgSemantic::BarycentricCoord) {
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
            if (i >= tup.operands.size() || !md_as_u64(mod, tup.operands[i++], alignment))
                return false;
            if (desc.semantic == ArgSemantic::ObjectPayload) {
                if (!alignment ||
                    alignment > NVAIR_MAX_PAYLOAD_BYTES ||
                    (alignment & (alignment - 1u)) ||
                    (desc.alignment && desc.alignment != alignment)) {
                    desc.alignment = UINT32_MAX;
                } else {
                    desc.alignment = static_cast<uint32_t>(alignment);
                }
            } else {
                if (alignment > UINT16_MAX ||
                    (alignment & (alignment - 1)) ||
                    (has_alignment && desc.alignment != alignment))
                    return false;
                desc.alignment = static_cast<uint32_t>(alignment);
                has_alignment = true;
            }
        } else if (tag == "air.arg_type_size") {
            uint64_t sz = 0;
            if (i >= tup.operands.size() || !md_as_u64(mod, tup.operands[i++], sz))
                return false;
            if (sz > UINT32_MAX)
                return false;
            if (desc.semantic == ArgSemantic::ObjectPayload &&
                (!sz || sz > NVAIR_MAX_PAYLOAD_BYTES || (desc.elem_size && desc.elem_size != sz)))
                desc.elem_size = UINT32_MAX;
            else
                desc.elem_size = static_cast<uint32_t>(sz);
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
    if (desc.semantic == ArgSemantic::Buffer) {
        if (desc.type_name == "void") {
            if (desc.has_structure || desc.elem_size || desc.alignment || desc.buffer_size)
                return false;
        } else if (has_alignment && !desc.alignment) {
            return false;
        }
    }
    desc.has_location = has_location_index;
    if (desc.semantic == ArgSemantic::StageInput && has_location_index) {
        // The semantic may follow the location, and resource slots have different bounds.
        if (exceeds_varying_range)
            return false;
        desc.user_loc = desc.location_index;
        desc.has_explicit_location = true;
    }
    // AIR encodes [[threadgroup(N)]] arguments as "air.buffer" with address space 3.
    if (desc.semantic == ArgSemantic::Buffer && desc.address_space == NVAIR_ADDRESS_SPACE_THREADGROUP) {
        desc.semantic = ArgSemantic::Threadgroup;
    }
    return true;
}

static bool parse_output_tuple(const AirModule &mod, const AirMetadata &tup, uint32_t field_idx, AirOutDesc &desc) {
    desc.field_index = field_idx;
    size_t i = 0;
    while (i < tup.operands.size()) {
        std::string tag;
        if (!md_as_string(mod, tup.operands[i], tag)) {
            ++i;
            continue;
        }
        ++i;

        if (tag == "air.function_constant") {
            desc.predicate = predicate_global(mod, tup, i);
        } else if (tag == "air.raster_order_group") {
            desc.raster_order_group = true;
        } else if (tag == "air.position") {
            desc.semantic = OutSemantic::Position;
        } else if (tag == "air.point_size") {
            desc.semantic = OutSemantic::PointSize;
        } else if (tag == "air.render_target" || tag == "air.dual_source_blending") {
            const bool dual = tag == "air.dual_source_blending";
            if (!dual) {
                desc.semantic = OutSemantic::RenderTarget;
                parse_target(mod, tup, i, desc.index, desc.location_global_val);
            }
            uint64_t index = dual ? 1 : desc.blend_index;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], index))
                ++i;
            if (index > 1)
                return false;
            desc.blend_index = static_cast<uint32_t>(index);
        } else if (tag == "air.depth") {
            desc.semantic = OutSemantic::Depth;
        } else if (tag == "air.accept_intersection") {
            desc.semantic = OutSemantic::AcceptIntersection;
        } else if (tag == "air.continue_search") {
            desc.semantic = OutSemantic::ContinueSearch;
        } else if (tag == "air.distance") {
            desc.semantic = OutSemantic::Distance;
        } else if (tag == "air.stencil") {
            desc.semantic = OutSemantic::Stencil;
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
        } else if (tag == "air.vertex_output" || tag == "air.location" || tag == "air.location_index") {
            const bool vertex = tag == "air.vertex_output";
            if (vertex)
                desc.semantic = OutSemantic::UserOutput;
            uint64_t loc = 0;
            std::string name;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], loc)) {
                if (loc >= MAX_VARYING)
                    return false;
                desc.user_loc = static_cast<uint32_t>(loc);
                desc.has_explicit_location = true;
                ++i;
            } else if (!vertex) {
                return false;
            } else if (i < tup.operands.size() &&
                       md_as_string(mod, tup.operands[i], name) &&
                       !name.starts_with("air.")) {
                desc.attr_name = name;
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
        }
    }
    return true;
}

static NVAirStatus parse_stage_entries(const AirModule &mod,
                                       const char *md_key,
                                       NVAirStage stage,
                                       const uint16_t air_ver[3],
                                       const uint16_t metal_ver[3],
                                       const std::string &language,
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
        if (stage == NVAIR_STAGE_UNKNOWN) {
            std::string tag;
            ep.intersection = IntersectionKind::Unsupported;
            if (entry_md->operands.size() > 3 && md_as_string(mod, entry_md->operands[3], tag)) {
                if (tag == "air.triangle")
                    ep.intersection = IntersectionKind::Triangle;
                else if (tag == "air.bounding_box")
                    ep.intersection = IntersectionKind::BoundingBox;
            }
            for (size_t i = 4; i < entry_md->operands.size(); ++i) {
                if (!md_as_string(mod, entry_md->operands[i], tag))
                    continue;
                if (tag == "air.instancing")
                    ep.instancing = true;
                else if (tag == "air.triangle_data")
                    ep.triangle_data = true;
                else if (tag == "air.world_space_data")
                    ep.world_space_data = true;
                else
                    ep.intersection = IntersectionKind::Unsupported;
            }
        }
        std::memcpy(ep.air_version, air_ver, sizeof(ep.air_version));
        std::memcpy(ep.metal_version, metal_ver, sizeof(ep.metal_version));

        // Output descriptors (operand 1)
        if (entry_md->operands.size() > 1) {
            const AirMetadata *out_list = resolve_md_1based(mod, entry_md->operands[1]);
            if (out_list && out_list->kind == MdKind::Tuple) {
                for (uint32_t oi = 0; oi < out_list->operands.size(); ++oi) {
                    const AirMetadata *ot = resolve_md_1based(mod, out_list->operands[oi]);
                    if (!ot || ot->kind != MdKind::Tuple) {
                        continue;
                    }
                    AirOutDesc od;
                    if (!parse_output_tuple(mod, *ot, oi, od)) {
                        out_err = "Invalid output location or blend index";
                        return NVAIR_ERR_UNSUPPORTED_IR;
                    }
                    ep.outputs.push_back(std::move(od));
                }
            }
        }

        // Input / resource argument descriptors (operand 2)
        if (entry_md->operands.size() > 2) {
            const AirMetadata *in_list = resolve_md_1based(mod, entry_md->operands[2]);
            if (in_list && in_list->kind == MdKind::Tuple) {
                std::unordered_set<uint32_t> explicit_in_locs;
                for (uint32_t ai = 0; ai < in_list->operands.size(); ++ai) {
                    const AirMetadata *at = resolve_md_1based(mod, in_list->operands[ai]);
                    if (!at || at->kind != MdKind::Tuple) {
                        continue;
                    }
                    AirArgDesc ad;
                    ad.arg_index = ai;
                    if (!parse_arg_tuple(mod, *at, ad, &ep)) {
                        out_err = "Invalid AIR argument metadata";
                        return NVAIR_ERR_UNSUPPORTED_IR;
                    }
                    if (ad.semantic == ArgSemantic::StageInput && ad.has_explicit_location) {
                        explicit_in_locs.insert(ad.user_loc);
                    }
                    // Infer address space from argument pointer type if metadata omitted it.
                    const AirFunction &fn = mod.functions[fn_idx];
                    if (ad.address_space == 0 && ad.arg_index < fn.arg_vals.size()) {
                        const AirValue *av = get_value(mod, &fn, fn.arg_vals[ad.arg_index]);
                        if (av) {
                            ad.address_space = av->addrspace;
                            if (ad.address_space == 0 && av->type_id < mod.types.size()) {
                                const AirType &at_ty = mod.types[av->type_id];
                                if (at_ty.kind == TypeKind::Pointer || at_ty.kind == TypeKind::OpaquePointer) {
                                    ad.address_space = at_ty.addrspace;
                                }
                            }
                        }
                    }
                    if (ad.semantic == ArgSemantic::Buffer && ad.address_space == NVAIR_ADDRESS_SPACE_THREADGROUP) {
                        ad.semantic = ArgSemantic::Threadgroup;
                    } else if (ad.semantic == ArgSemantic::Buffer && ad.address_space == 0u) {
                        ad.address_space = 1u;
                    }
                    ep.args.push_back(std::move(ad));
                }
                uint32_t frag_in_loc = 0;
                for (auto &ad : ep.args) {
                    if (ad.semantic == ArgSemantic::StageInput && !ad.has_explicit_location && !ad.attr_name.empty()) {
                        while (explicit_in_locs.count(frag_in_loc)) {
                            ++frag_in_loc;
                        }
                        ad.user_loc = frag_in_loc++;
                    }
                }

                // Assign collision-free Metal slots and reflection names for GL-AIR uniform/texture/sampler bindings.
                constexpr uint32_t kGlVsUboBase = 18u;
                constexpr uint32_t kGlFsUboBase = 2u;
                // Reserve vertex stream buffer slots 2..17 in vertex shaders so UBOs/TF never collide.
                constexpr uint32_t kGlVsStreamMask = 0x0003FFFCu;
                bool is_gl_tag_air = false;
                bool has_instance_id = false;
                uint32_t used_buf_mask = (stage == NVAIR_STAGE_VERTEX) ? kGlVsStreamMask : 0u;
                for (const auto &ad : ep.args) {
                    has_instance_id |=
                        ad.semantic == ArgSemantic::InstanceId && ad.arg_index < mod.functions[fn_idx].arg_vals.size();
                    if (ad.is_gl_default_uniform || ad.is_gl_uniform || ad.is_gl_tf_buffer || ad.has_gl_binding) {
                        is_gl_tag_air = true;
                    }
                    if ((ad.semantic == ArgSemantic::Buffer || ad.semantic == ArgSemantic::ResourceHandle) &&
                        !ad.is_gl_default_uniform &&
                        !ad.is_gl_uniform &&
                        !ad.is_gl_tf_buffer &&
                        ad.location_index < NV_ROOT_CBUF_MAX_BUFFERS) {
                        used_buf_mask |= (1u << ad.location_index);
                    }
                }
                ep.metal_instance_id =
                    stage == NVAIR_STAGE_VERTEX && language == "Metal" && !is_gl_tag_air && has_instance_id;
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
                if (language.rfind("OpenGL", 0) == 0) {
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
            if (tag == "air.patch") {
                std::string domain, key;
                uint64_t points = 0;
                if (stage != NVAIR_STAGE_VERTEX ||
                    ep.patch_enabled ||
                    extra->operands.size() != 4 ||
                    !md_as_string(mod, extra->operands[1], domain) ||
                    (domain != "quad" && domain != "triangle") ||
                    !md_as_string(mod, extra->operands[2], key) ||
                    key != "air.patch_control_point" ||
                    !md_as_u64(mod, extra->operands[3], points) ||
                    points > NVAIR_MAX_PATCH_POINTS) {
                    out_err = "Invalid AIR patch declaration";
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                ep.patch_enabled = true;
                ep.patch_quad = domain == "quad";
                ep.patch_points = static_cast<uint8_t>(points);
            } else if (stage == NVAIR_STAGE_OBJECT && tag == "air.max_mesh_work_groups") {
                uint64_t n = 0;
                if (extra->operands.size() != 2 ||
                    !md_as_u64(mod, extra->operands[1], n) ||
                    !n ||
                    n > UINT32_MAX ||
                    (ep.max_mesh_workgroups && ep.max_mesh_workgroups != n)) {
                    out_err = "Invalid mesh grid limit";
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                ep.max_mesh_workgroups = static_cast<uint32_t>(n);
            } else if ((stage == NVAIR_STAGE_COMPUTE || stage == NVAIR_STAGE_OBJECT || stage == NVAIR_STAGE_MESH) &&
                       (tag == "air.max_work_group_size" || tag == "air.max_total_threads_per_threadgroup")) {
                uint64_t n = 0;
                if (extra->operands.size() != 2 ||
                    !md_as_u64(mod, extra->operands[1], n) ||
                    !n ||
                    n > NVAIR_MAX_WORKGROUP_THREADS ||
                    (ep.max_threads_per_threadgroup && n != ep.max_threads_per_threadgroup)) {
                    out_err = "Invalid threadgroup limit";
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                ep.max_threads_per_threadgroup = static_cast<uint16_t>(n);
            } else if (tag == "air.max_total_threads_per_threadgroup" && extra->operands.size() >= 2) {
                uint64_t n = 0;
                if (md_as_u64(mod, extra->operands[1], n) && n > 0 && n <= NVAIR_MAX_WORKGROUP_THREADS) {
                    ep.workgroup_size[0] = static_cast<uint16_t>(n);
                    ep.workgroup_size[1] = 1;
                    ep.workgroup_size[2] = 1;
                    ep.has_fixed_workgroup_size = true;
                }
            } else if (tag == "air.threads_per_threadgroup" ||
                       tag == "reqd_work_group_size" ||
                       tag == "air.work_group_size") {
                uint64_t x = 1, y = 1, z = 1;
                const bool parsed = extra->operands.size() == 4 &&
                                    md_as_u64(mod, extra->operands[1], x) &&
                                    md_as_u64(mod, extra->operands[2], y) &&
                                    md_as_u64(mod, extra->operands[3], z);
                if ((stage == NVAIR_STAGE_COMPUTE || stage == NVAIR_STAGE_OBJECT || stage == NVAIR_STAGE_MESH) &&
                    (!parsed ||
                     !nvair_workgroup_threads(x, y, z) ||
                     (ep.has_fixed_workgroup_size &&
                      (x != ep.workgroup_size[0] || y != ep.workgroup_size[1] || z != ep.workgroup_size[2])))) {
                    out_err = "Invalid required threadgroup size";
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

NVAirStatus decode_air_entry_points(AirModule &mod, std::vector<AirEntryPoint> &out_entries, std::string &out_err) {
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

    std::string language;
    auto lit = mod.named_metadata.find("air.language_version");
    if (lit != mod.named_metadata.end() && !lit->second.empty()) {
        const AirMetadata *lm = resolve_md_0based(mod, lit->second[0]);
        if (lm && lm->kind == MdKind::Tuple) {
            size_t base = 0;
            if (!lm->operands.empty() && md_as_string(mod, lm->operands[0], language))
                base = 1;
            for (size_t i = 0; i < 3 && (base + i) < lm->operands.size(); ++i) {
                uint64_t n = 0;
                if (md_as_u64(mod, lm->operands[base + i], n)) {
                    metal_ver[i] = static_cast<uint16_t>(n);
                }
            }
        }
    }

    NVAirStatus st =
        parse_stage_entries(mod, "air.vertex", NVAIR_STAGE_VERTEX, air_ver, metal_ver, language, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }
    st = parse_stage_entries(
        mod, "air.fragment", NVAIR_STAGE_FRAGMENT, air_ver, metal_ver, language, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }
    st =
        parse_stage_entries(mod, "air.kernel", NVAIR_STAGE_COMPUTE, air_ver, metal_ver, language, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }
    st = parse_stage_entries(mod, "air.mesh", NVAIR_STAGE_MESH, air_ver, metal_ver, language, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }
    st = parse_stage_entries(mod, "air.object", NVAIR_STAGE_OBJECT, air_ver, metal_ver, language, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }
    // Intersection callbacks carry arguments and function constants but have no standalone shader stage.
    st = parse_stage_entries(
        mod, "air.intersection", NVAIR_STAGE_UNKNOWN, air_ver, metal_ver, language, out_entries, out_err);
    if (st != NVAIR_OK) {
        return st;
    }

    auto fcit = mod.named_metadata.find("air.function_constants");
    if (fcit != mod.named_metadata.end()) {
        for (uint32_t md_id : fcit->second) {
            const auto *tuple = resolve_md_0based(mod, md_id);
            if (!tuple || tuple->kind != MdKind::Tuple || tuple->operands.size() < 2) {
                out_err = "Invalid AIR function constant declaration";
                return NVAIR_ERR_UNSUPPORTED_IR;
            }
            const auto &fields = tuple->operands;
            const auto *global = resolve_md_1based(mod, fields.front());
            // Short declarations put the index immediately after the global. Named ones insert type and name.
            const bool named = fields.size() >= 4;
            uint64_t index = 0, required = 0;
            if (!global ||
                global->kind != MdKind::Value ||
                !md_as_u64(mod, fields[named ? 3 : 1], index) ||
                index > UINT32_MAX ||
                (fields.size() >= 5 && !md_as_u64(mod, fields[4], required))) {
                out_err = "Invalid AIR function constant metadata";
                return NVAIR_ERR_UNSUPPORTED_IR;
            }
            const auto id = global->value_id;
            mod.func_const_globals[id] = static_cast<uint32_t>(index);
            std::string name;
            if (named && md_as_string(mod, fields[2], name) && !name.empty())
                mod.func_const_names[id] = name;
            if (required)
                mod.required_constants.push_back(id);
        }
    }

    if (out_entries.empty()) {
        for (const char *key : {"air.vertex",
                                "air.fragment",
                                "air.kernel",
                                "air.mesh",
                                "air.object",
                                "air.tile",
                                "air.intersection",
                                "air.geometry",
                                "air.tess_control",
                                "air.tess_evaluation"}) {
            if (mod.named_metadata.count(key)) {
                out_err = std::string("Unsupported or invalid AIR entry metadata: ") + key;
                return NVAIR_ERR_UNSUPPORTED_IR;
            }
        }
        // Raw LLVM bitcode without stage metadata may still describe a compute kernel.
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

    // The compute limit gives only the product. The function attribute also carries the shape in raw bitcode.
    for (auto &ep : out_entries) {
        if (ep.stage != NVAIR_STAGE_COMPUTE)
            continue;
        const uint32_t attrs = mod.functions[ep.func_index].param_attr_id;
        if (!attrs || attrs > mod.param_attr_lists.size())
            continue;
        for (uint32_t id : mod.param_attr_lists[attrs - 1]) {
            auto group = mod.param_attr_groups.find(id);
            if (group == mod.param_attr_groups.end() || !group->second.workgroup_size[0])
                continue;
            const auto &size = group->second.workgroup_size;
            if (ep.has_fixed_workgroup_size && memcmp(ep.workgroup_size, size, sizeof(size))) {
                out_err = "Conflicting required threadgroup sizes";
                return NVAIR_ERR_UNSUPPORTED_IR;
            }
            memcpy(ep.workgroup_size, size, sizeof(size));
            ep.has_fixed_workgroup_size = true;
        }
    }

    if (out_entries.empty()) {
        out_err = "no shader entry points found in AIR bitcode";
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }
    return NVAIR_OK;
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

static bool parse_struct_info_into(const AirModule &mod,
                                   uint32_t struct_md_1based,
                                   uint32_t base_off,
                                   uint32_t base_arg,
                                   uint32_t layout_idx,
                                   ArgBufBuildState &st,
                                   uint32_t &io_max_end,
                                   uint32_t &io_max_align,
                                   int depth) {
    if (depth > 16) {
        return false;
    }
    const AirMetadata *tup = resolve_md_1based(mod, struct_md_1based);
    if (!tup || tup->kind != MdKind::Tuple) {
        return false;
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

        const uint64_t outer_count = arr_len ? arr_len : 1;
        const uint64_t elem_sz = sz ? sz : sizeof(uint64_t);
        if (off > UINT32_MAX - base_off || outer_count > (UINT32_MAX - base_off - off) / elem_sz)
            return false;
        const uint32_t field_off = base_off + static_cast<uint32_t>(off);
        const uint32_t span = static_cast<uint32_t>(outer_count * elem_sz);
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
                if (!md_as_u64(mod, arg_op, rel_arg) || rel_arg > UINT32_MAX - base_arg)
                    return false;
                uint64_t sub_base_arg = base_arg + rel_arg;
                for (uint32_t k = 0; k < outer_count; ++k) {
                    const size_t first = st.per_layout_slots[layout_idx].size();
                    if (sub_base_arg > UINT32_MAX ||
                        !parse_struct_info_into(mod,
                                                pending_sub,
                                                field_off + static_cast<uint32_t>(k * elem_sz),
                                                static_cast<uint32_t>(sub_base_arg),
                                                layout_idx,
                                                st,
                                                io_max_end,
                                                io_max_align,
                                                depth + 1))
                        return false;
                    const auto &slots = st.per_layout_slots[layout_idx];
                    if (slots.size() == first)
                        break;
                    // MSL advances past the highest member ID, including gaps from explicit [[id]] attributes.
                    sub_base_arg = static_cast<uint64_t>(slots.back().arg_index) + 1;
                }
            } else if (am && am->kind == MdKind::Tuple) {
                NVAirArgSlotKind kind = NVAIR_ARG_SLOT_CONSTANT;
                uint64_t loc_idx = 0;
                uint64_t loc_arr = 1;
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
                    } else if (const auto *resource = resource_tag(ltag)) {
                        kind = resource->slot;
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
                    } else if (ltag == "air.location_index") {
                        uint64_t v = 0;
                        if (j + 1 < am->operands.size() && md_as_u64(mod, am->operands[j + 1], v)) {
                            loc_idx = v;
                        }
                        if (j + 2 < am->operands.size() && md_as_u64(mod, am->operands[j + 2], v) && v > 0) {
                            loc_arr = v;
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
                    if (nested_idx < 0)
                        return false;
                }

                if (kind != NVAIR_ARG_SLOT_CONSTANT && io_max_align < 8u) {
                    io_max_align = 8u;
                }
                // The field size includes the resource array in air.location_index, but excludes outer C arrays.
                if (elem_sz % loc_arr ||
                    loc_idx > UINT32_MAX - base_arg ||
                    outer_count * loc_arr - 1 > UINT32_MAX - base_arg - loc_idx)
                    return false;
                const uint32_t count = static_cast<uint32_t>(outer_count * loc_arr);
                const uint32_t stride = static_cast<uint32_t>(elem_sz / loc_arr);
                for (uint32_t k = 0; k < count; ++k) {
                    NVAirArgBufferSlot slot {};
                    slot.arg_index = base_arg + static_cast<uint32_t>(loc_idx) + k;
                    slot.byte_offset = field_off + k * stride;
                    slot.byte_size = stride;
                    slot.kind = kind;
                    slot.nested_layout_index = nested_idx;
                    st.per_layout_slots[layout_idx].push_back(slot);
                }
            }
        }
        pending_sub = 0;
    }
    return true;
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
    if (!parse_struct_info_into(mod, struct_md_1based, 0, 0, idx, st, max_end, max_align, depth))
        return -1;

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

    static const char *const kStageKeys[] {
        "air.kernel", "air.vertex", "air.fragment", "air.mesh", "air.object", "air.intersection"};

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
    if (build_layout_from_struct_info(mod, struct_md, decl_size, decl_align, st, 0) < 0)
        return NVAIR_ERR_UNSUPPORTED_IR;

    out_layouts = std::move(st.layouts);
    for (size_t li = 0; li < out_layouts.size(); ++li) {
        out_layouts[li].first_slot = static_cast<uint32_t>(out_slots.size());
        out_layouts[li].num_slots = static_cast<uint32_t>(st.per_layout_slots[li].size());
        out_slots.insert(out_slots.end(), st.per_layout_slots[li].begin(), st.per_layout_slots[li].end());
    }
    return NVAIR_OK;
}

}
