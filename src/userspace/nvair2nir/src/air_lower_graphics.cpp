//
// air_lower_graphics.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

#include <cctype>
#include <string_view>

namespace nvair {

struct AirTexBindingTypeInfo {
    bool is_depth = false;
    uint8_t data_type = 0u;
};

static bool is_ident_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

static bool has_ident_token(const std::string &s, const char *tok) {
    const size_t tlen = std::strlen(tok);
    size_t pos = 0;
    while ((pos = s.find(tok, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0) || !is_ident_char(s[pos - 1]);
        const size_t end = pos + tlen;
        const bool right_ok = (end == s.size()) || !is_ident_char(s[end]);
        if (left_ok && right_ok) {
            return true;
        }
        pos += 1;
    }
    return false;
}

static AirTexBindingTypeInfo parse_air_tex_binding_type(const AirModule &mod, uint32_t ty_id, const AirArgDesc *ad) {
    AirTexBindingTypeInfo info {};
    const std::string &tn = ad ? ad->type_name : std::string {};

    if (!tn.empty()) {
        const size_t lt = tn.find('<');
        const std::string outer = (lt != std::string::npos) ? tn.substr(0, lt) : tn;
        if (outer.find("depth2d") != std::string::npos ||
            outer.find("depthcube") != std::string::npos ||
            has_ident_token(outer, "depth")) {
            info.is_depth = true;
        }
        std::string elem_tok = tn;
        if (lt != std::string::npos) {
            const size_t gt = tn.find('>', lt + 1);
            const size_t comma = tn.find(',', lt + 1);
            const size_t end = std::min(gt, comma);
            elem_tok = tn.substr(lt + 1, end != std::string::npos ? end - (lt + 1) : std::string::npos);
        }
        if (has_ident_token(elem_tok, "uint") ||
            has_ident_token(elem_tok, "ushort") ||
            has_ident_token(elem_tok, "uchar") ||
            has_ident_token(elem_tok, "u32") ||
            has_ident_token(elem_tok, "u16") ||
            has_ident_token(elem_tok, "u8")) {
            info.data_type = 2u;
        } else if (has_ident_token(elem_tok, "int") ||
                   has_ident_token(elem_tok, "short") ||
                   has_ident_token(elem_tok, "char") ||
                   has_ident_token(elem_tok, "i32") ||
                   has_ident_token(elem_tok, "i16") ||
                   has_ident_token(elem_tok, "i8")) {
            info.data_type = 1u;
        }
    }

    if (!info.is_depth && ty_id < mod.types.size()) {
        const AirType &pt = mod.types[ty_id];
        if (pt.kind == TypeKind::Pointer && pt.elem_type < mod.types.size()) {
            const std::string &sn = mod.types[pt.elem_type].name;
            if (sn.find("depth2d") != std::string::npos ||
                sn.find("depthcube") != std::string::npos ||
                sn.find("_depth_") != std::string::npos) {
                info.is_depth = true;
            }
        }
    }
    return info;
}

static TypeKind parse_air_io_components(const AirModule &mod,
                                        uint32_t ty_id,
                                        const std::string &type_name,
                                        bool is_interp_ptr,
                                        unsigned &out_comps,
                                        const glsl_type *&out_glsl) {
    if (!is_interp_ptr) {
        out_comps = value_num_components(mod, ty_id);
        out_glsl = air_type_to_glsl(mod, ty_id);
        return TypeKind::Void;
    }

    if (ty_id < mod.types.size()) {
        const AirType &pt = mod.types[ty_id];
        if (pt.kind == TypeKind::Pointer && pt.elem_type < mod.types.size()) {
            const AirType &et = mod.types[pt.elem_type];
            if (et.kind == TypeKind::Vector ||
                et.kind == TypeKind::Half ||
                et.kind == TypeKind::BFloat ||
                et.kind == TypeKind::Float ||
                et.kind == TypeKind::Double ||
                et.kind == TypeKind::Integer) {
                out_comps = value_num_components(mod, pt.elem_type);
                out_glsl = air_type_to_glsl(mod, pt.elem_type);
                return et.kind == TypeKind::Vector && et.elem_type < mod.types.size() ? mod.types[et.elem_type].kind
                                                                                      : et.kind;
            }
        }
    }

    std::string spec = type_name;
    const size_t lt = spec.find('<');
    if (lt != std::string::npos) {
        const size_t gt = spec.find('>', lt + 1);
        const size_t comma = spec.find(',', lt + 1);
        const size_t end = std::min(gt, comma);
        spec = spec.substr(lt + 1, end != std::string::npos ? end - (lt + 1) : std::string::npos);
    }

    TypeKind scalar = TypeKind::Void;
    auto scalar_kind = [](std::string_view name) {
        if (name == "float" || name == "f32")
            return TypeKind::Float;
        if (name == "half" || name == "f16")
            return TypeKind::Half;
        return TypeKind::Void;
    };
    auto has_vec_width = [&](unsigned n) -> bool {
        const char d = static_cast<char>('0' + n);
        static const char *const kPrefixes[] {
            "float",
            "half",
            "bfloat",
            "int",
            "uint",
            "short",
            "ushort",
            "char",
            "uchar",
            "vec",
        };
        for (const char *pfx : kPrefixes) {
            std::string tok(pfx);
            tok.push_back(d);
            if (has_ident_token(spec, tok.c_str())) {
                scalar = scalar_kind(pfx);
                return true;
            }
        }
        static const char *const kAirSuffixes[] {"f32", "f16", "bf16", "i32", "u32", "i16", "u16", "i8", "u8"};
        for (const char *sfx : kAirSuffixes) {
            std::string tok("v");
            tok.push_back(d);
            tok.append(sfx);
            if (has_ident_token(spec, tok.c_str())) {
                scalar = scalar_kind(sfx);
                return true;
            }
        }
        return false;
    };

    if (has_vec_width(4u)) {
        out_comps = 4u;
        out_glsl = glsl_vec4_type();
    } else if (has_vec_width(3u)) {
        out_comps = 3u;
        out_glsl = glsl_vec_type(3);
    } else if (has_vec_width(2u)) {
        out_comps = 2u;
        out_glsl = glsl_vec2_type();
    } else if (!spec.empty()) {
        out_comps = 1u;
        out_glsl = glsl_float_type();
    } else {
        out_comps = 4u;
        out_glsl = glsl_vec4_type();
    }
    return out_comps == 1 ? scalar_kind(spec) : scalar;
}

void AirToNirConverter::populate_entry_args() {
    refl.stage = ep.stage;
    std::memcpy(refl.air_version, ep.air_version, sizeof(refl.air_version));
    std::memcpy(refl.metal_version, ep.metal_version, sizeof(refl.metal_version));
    std::snprintf(refl.entry_name, sizeof(refl.entry_name), "%s", ep.name.c_str());
    std::memcpy(refl.workgroup_size, ep.workgroup_size, sizeof(refl.workgroup_size));
    refl.has_fixed_workgroup_size = ep.has_fixed_workgroup_size;
    refl.max_vertices = ep.max_vertices;
    refl.max_primitives = ep.max_primitives;

    std::unordered_map<uint32_t, const AirArgDesc *> by_arg;
    for (const auto &ad : ep.args) {
        by_arg[ad.arg_index] = &ad;
    }
    analyze_hw_cbuf_args(by_arg);

    if (opts && opts->opencl_mode) {
        NVAirBinding &dispatch = refl.bindings[refl.num_bindings++];
        dispatch.kind = NVAIR_BINDING_BUFFER;
        dispatch.access = NVAIR_ACCESS_READ;
        dispatch.slot = NVAIR_CL_DISPATCH_SLOT;
        dispatch.array_size = 1;
        dispatch.address_space = kAddrSpaceConstant;
        dispatch.elem_size = 16;
        dispatch.alignment = 4;
        dispatch.arg_index = kInvalidId;
        std::snprintf(dispatch.name, sizeof(dispatch.name), "dispatch");
    }

    auto reserve_binding = [&](bool required) -> NVAirBinding * {
        if (refl.num_bindings < NVAIR_MAX_BINDINGS)
            return &refl.bindings[refl.num_bindings++];
        if (!required)
            return nullptr;
        // Preserve storage and table bindings when texture or sampler reflection is truncated.
        for (uint32_t j = refl.num_bindings; j > 0; --j) {
            auto &binding = refl.bindings[j - 1];
            if (binding.kind == NVAIR_BINDING_TEXTURE || binding.kind == NVAIR_BINDING_SAMPLER) {
                binding = NVAirBinding {};
                return &binding;
            }
        }
        err = "Too many required AIR bindings";
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        return nullptr;
    };

    std::unordered_map<uint32_t, uint32_t> entry_aspaces;
    for (uint32_t i = 0; i < fn.arg_vals.size(); ++i) {
        const AirArgDesc *ad = by_arg.count(i) ? by_arg[i] : nullptr;
        if (ad && ad->address_space) {
            entry_aspaces[fn.arg_vals[i]] = ad->address_space;
        }
    }
    std::unordered_set<uint32_t> gw_active;
    gw_active.insert(ep.func_index);
    const bool zero_global_writes = !fn_may_write_global_memory(fn, entry_aspaces, gw_active, 0);

    for (uint32_t i = 0; i < fn.arg_vals.size(); ++i) {
        const uint32_t vid = fn.arg_vals[i];
        const AirValue *av = get_value(mod, &fn, vid);
        const uint32_t ty_id = av ? av->type_id : kInvalidId;
        const unsigned comps = value_num_components(mod, ty_id);
        const unsigned bits = scalar_bit_size(mod, ty_id);

        const AirArgDesc *ad = by_arg.count(i) ? by_arg[i] : nullptr;
        const ArgSemantic sem = graphics_arg_semantic(mod, ty_id, ad);
        uint32_t loc = ad ? ad->location_index : i;
        if (ad && ad->location_global_val != kInvalidId) {
            auto git = const_global_bytes.find(ad->location_global_val);
            if (git != const_global_bytes.end() && !git->second.empty()) {
                uint32_t eval_loc = 0;
                std::memcpy(&eval_loc, git->second.data(), std::min<size_t>(sizeof(eval_loc), git->second.size()));
                loc = eval_loc;
            }
        }

        nir_def *arg_def = nullptr;
        switch (sem) {
        case ArgSemantic::Buffer:
        case ArgSemantic::VisibleFunctionTable:
        case ArgSemantic::IndirectBuffer: {
            const bool table = sem == ArgSemantic::VisibleFunctionTable;
            if (table && (loc >= NV_ROOT_CBUF_MAX_BUFFERS || ad->array_size > NV_ROOT_CBUF_MAX_BUFFERS - loc)) {
                err = "Invalid visible function table binding";
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                return;
            }
            const uint32_t slot = std::min<uint32_t>(loc, NV_ROOT_CBUF_MAX_BUFFERS - 1);
            if (hw_cbuf_ptrs.count(vid)) {
                arg_def = nir_imm_int(&b, 0);
            } else {
                const uint32_t off = NV_ROOT_CBUF_BUFFERS_OFFSET + slot * 8u;
                arg_def = emit_ldc(&b, 1, 64, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), 8);
            }
            ptr_addrspace[vid] = ad && ad->address_space ? ad->address_space : kAddrSpaceDevice;
            if (hw_cbuf_ptrs.count(vid)) {
                ptr_known_align[vid] = 16u;
            }
            const AirParamAttr pa = mod.get_param_attr(fn.param_attr_id, i + 1u);
            if (pa.align > 0u) {
                const uint32_t clamped = std::min<uint32_t>(pa.align, 16u);
                ptr_known_align[vid] = std::max(ptr_known_align[vid], clamped);
            }
            // Allow ACCESS_CAN_REORDER / LDG.CONSTANT only for constant-space buffers, zero-write kernels,
            // explicit noalias+unwritten params, or unwritten params whose reads strictly precede all global writes.
            bool is_ro_seed = (ptr_addrspace[vid] == kAddrSpaceConstant) || zero_global_writes;
            if (!is_ro_seed) {
                std::unordered_set<uint64_t> active_pairs;
                if (!fn_param_may_be_written_or_escape(fn, vid, active_pairs, 0) &&
                    (pa.is_noalias || fn_param_reads_precede_all_global_writes(fn, vid, entry_aspaces))) {
                    is_ro_seed = true;
                }
            }
            if (is_ro_seed) {
                readonly_ptrs.insert(vid);
            }
            if (auto *binding = reserve_binding(table)) {
                auto &rb = *binding;
                rb.kind = table                                ? NVAIR_BINDING_VISIBLE_FUNCTION_TABLE
                          : sem == ArgSemantic::IndirectBuffer ? NVAIR_BINDING_INDIRECT_BUFFER
                                                               : NVAIR_BINDING_BUFFER;
                rb.access = ad ? ad->access : NVAIR_ACCESS_READ_WRITE;
                rb.slot = slot;
                rb.array_size = ad ? ad->array_size : 1;
                rb.address_space = ptr_addrspace[vid];
                rb.elem_size = ad ? ad->elem_size : 0;
                if (ad && opts && opts->opencl_mode) {
                    rb.alignment = ad->alignment;
                }
                rb.arg_index = i;
                if (ad) {
                    std::snprintf(rb.name, sizeof(rb.name), "%s", ad->name.c_str());
                }
            }
            break;
        }
        case ArgSemantic::Texture: {
            const uint32_t slot = std::min<uint32_t>(loc, NV_ROOT_CBUF_MAX_TEXTURES - 1);
            const uint32_t off = NV_ROOT_CBUF_TEXTURES_OFFSET + slot * 4u;
            arg_def = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), 4);
            handle_tex_slot[vid] = slot;
            if (refl.num_bindings < NVAIR_MAX_BINDINGS) {
                NVAirBinding &rb = refl.bindings[refl.num_bindings++];
                rb.kind = NVAIR_BINDING_TEXTURE;
                rb.access = ad ? ad->access : NVAIR_ACCESS_SAMPLE;
                rb.slot = slot;
                rb.array_size = ad ? ad->array_size : 1;
                rb.address_space = kAddrSpaceDevice;
                rb.arg_index = i;
                if (ad) {
                    std::snprintf(rb.name, sizeof(rb.name), "%s", ad->name.c_str());
                }
                const AirTexBindingTypeInfo tinfo = parse_air_tex_binding_type(mod, ty_id, ad);
                rb.is_depth_texture = tinfo.is_depth;
                rb.tex_data_type = tinfo.data_type;
                if (ad && opts && opts->opencl_mode) {
                    const auto &type = ad->type_name;
                    rb.texture_dimension = type.find("texture3d") == 0 ? 3 : type.find("texture1d") == 0 ? 1 : 2;
                }
            }
            break;
        }
        case ArgSemantic::Sampler: {
            if (loc >= NV_ROOT_CBUF_MAX_SAMPLERS) {
                err = "sampler binding slot " +
                      std::to_string(loc) +
                      " exceeds hardware limit (" +
                      std::to_string(NV_ROOT_CBUF_MAX_SAMPLERS) +
                      ")";
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                return;
            }
            const uint32_t slot = loc;
            const uint32_t off = NV_ROOT_CBUF_SAMPLERS_OFFSET + slot * 4u;
            arg_def = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), 4);
            handle_samp_slot[vid] = slot;
            if (refl.num_bindings < NVAIR_MAX_BINDINGS) {
                NVAirBinding &rb = refl.bindings[refl.num_bindings++];
                rb.kind = NVAIR_BINDING_SAMPLER;
                rb.access = NVAIR_ACCESS_READ;
                rb.slot = slot;
                rb.array_size = ad ? ad->array_size : 1;
                rb.address_space = kAddrSpaceConstant;
                rb.arg_index = i;
                if (ad) {
                    std::snprintf(rb.name, sizeof(rb.name), "%s", ad->name.c_str());
                }
            }
            break;
        }
        case ArgSemantic::Threadgroup: {
            const uint32_t slot =
                ep.stage == NVAIR_STAGE_OBJECT ? loc : std::min<uint32_t>(loc, NV_ROOT_CBUF_MAX_TG_BUFFERS - 1);
            const uint32_t off = NV_ROOT_CBUF_TG_OFFSETS_OFFSET + slot * 4u;
            arg_def = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), 4);
            ptr_addrspace[vid] = kAddrSpaceThreadgroup;
            ptr_known_align[vid] = 16u;
            if (ep.stage == NVAIR_STAGE_MESH) {
                const uint32_t min_tg = std::max<uint32_t>(ad ? ad->elem_size : 0u, 4096u);
                if (nir->info.shared_size < min_tg) {
                    nir->info.shared_size = min_tg;
                }
            }
            if (auto *binding = reserve_binding(ep.stage == NVAIR_STAGE_OBJECT)) {
                auto &rb = *binding;
                rb.kind = NVAIR_BINDING_THREADGROUP;
                rb.access = NVAIR_ACCESS_READ_WRITE;
                rb.slot = slot;
                rb.array_size = 1;
                rb.address_space = kAddrSpaceThreadgroup;
                if (ad && opts && opts->opencl_mode) {
                    rb.alignment = ad->alignment;
                }
                rb.arg_index = i;
                if (ad) {
                    std::snprintf(rb.name, sizeof(rb.name), "%s", ad->name.c_str());
                }
            }
            break;
        }
        case ArgSemantic::ObjectPayload: {
            arg_def = nir_imm_int(&b, 0);
            ptr_addrspace[vid] = kAddrSpaceObjectPayload;
            const uint32_t psz = payload_arg_bytes(ad);
            nir->info.task_payload_size = std::max(nir->info.task_payload_size, psz);
            if (auto *rb = reserve_binding(true)) {
                rb->kind = NVAIR_BINDING_OBJECT_PAYLOAD;
                rb->access = ep.stage == NVAIR_STAGE_OBJECT ? NVAIR_ACCESS_READ_WRITE : NVAIR_ACCESS_READ;
                rb->array_size = 1;
                rb->address_space = kAddrSpaceObjectPayload;
                rb->elem_size = ad->elem_size;
                rb->payload_alignment = ad->alignment;
                rb->arg_index = i;
                std::snprintf(rb->name, sizeof(rb->name), "%s", ad->name.c_str());
            }
            break;
        }
        case ArgSemantic::Mesh: {
            arg_def = nir_imm_int(&b, 0);
            ptr_addrspace[vid] = kAddrSpaceMesh;
            break;
        }
        case ArgSemantic::MeshGridProperties: {
            arg_def = nir_imm_int(&b, 0);
            ptr_addrspace[vid] = kAddrSpaceThreadgroup;
            break;
        }
        case ArgSemantic::ThreadPosInGrid: {
            nir_def *position = global_position();
            arg_def = coerce_bits(&b, resize_vec(&b, position, comps), bits, false);
            break;
        }
        case ArgSemantic::ThreadPosInThreadgroup:
            arg_def = coerce_bits(&b, resize_vec(&b, nir_load_local_invocation_id(&b), comps), bits, false);
            break;
        case ArgSemantic::ThreadgroupPosInGrid:
            arg_def = coerce_bits(&b, resize_vec(&b, group_position(), comps), bits, false);
            break;
        case ArgSemantic::ThreadIndexInThreadgroup:
            arg_def = coerce_bits(&b, nir_load_local_invocation_index(&b), bits, false);
            break;
        case ArgSemantic::ThreadIndexInSimdgroup:
            arg_def = coerce_bits(&b, nir_load_subgroup_invocation(&b), bits, false);
            break;
        case ArgSemantic::SimdgroupIndexInThreadgroup:
            arg_def = coerce_bits(&b, nir_load_subgroup_id(&b), bits, false);
            break;
        case ArgSemantic::ThreadsPerSimdgroup:
            arg_def = nir_imm_intN_t(&b, 32, bits);
            break;
        case ArgSemantic::SimdgroupsPerThreadgroup:
            arg_def = coerce_bits(&b, nir_load_num_subgroups(&b), bits, false);
            break;
        case ArgSemantic::ThreadsPerGrid: {
            nir_def *g = nullptr;
            if (ep.stage == NVAIR_STAGE_MESH && opts && opts->has_object_shader) {
                g = nir_imul(&b, nir_load_num_workgroups(&b), nir_load_workgroup_size(&b));
            } else {
                g = emit_ldc(&b,
                             3,
                             32,
                             NV_ROOT_CBUF_INDEX,
                             nir_imm_int(&b, static_cast<int>(NV_ROOT_CBUF_GRID_THREADS_OFFSET)),
                             4);
            }
            arg_def = coerce_bits(&b, resize_vec(&b, g, comps), bits, false);
            break;
        }
        case ArgSemantic::ThreadgroupsPerGrid: {
            nir_def *g = nir_load_num_workgroups(&b);
            if (ep.stage == NVAIR_STAGE_OBJECT && opts && opts->nonuniform_dispatch) {
                nir_def *grid =
                    emit_ldc(&b, 3, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_GRID_THREADS_OFFSET), 4);
                g = nir_iadd_imm(&b, nir_udiv(&b, nir_iadd_imm(&b, grid, -1), dispatch_size()), 1);
            }
            arg_def = coerce_bits(&b, resize_vec(&b, g, comps), bits, false);
            break;
        }
        case ArgSemantic::DispatchThreadsPerThreadgroup:
            arg_def = coerce_bits(&b, resize_vec(&b, dispatch_size(), comps), bits, false);
            break;
        case ArgSemantic::ThreadsPerThreadgroup: {
            nir_def *g = nir_load_workgroup_size(&b);
            arg_def = coerce_bits(&b, resize_vec(&b, g, comps), bits, false);
            break;
        }
        case ArgSemantic::VertexId:
            arg_def = coerce_bits(&b, nir_load_vertex_id(&b), bits, false);
            break;
        case ArgSemantic::InstanceId: {
            nir_def *instance = nir_load_instance_id(&b);
            // NIR exposes the zero-based instance, Metal includes the draw's base instance.
            if (ep.metal_instance_id)
                instance = nir_iadd(&b, instance, nir_load_base_instance(&b));
            arg_def = coerce_bits(&b, instance, bits, false);
            break;
        }
        case ArgSemantic::BaseVertex:
            arg_def = coerce_bits(&b, nir_load_base_vertex(&b), bits, false);
            break;
        case ArgSemantic::BaseInstance:
            arg_def = coerce_bits(&b, nir_load_base_instance(&b), bits, false);
            break;
        case ArgSemantic::FrontFacing:
            arg_def = coerce_bits(&b, nir_load_front_face(&b, 1), bits, false);
            break;
        case ArgSemantic::SampleId:
            arg_def = coerce_bits(&b, nir_load_sample_id(&b), bits, false);
            break;
        case ArgSemantic::SampleMask:
            arg_def = coerce_bits(&b, nir_load_sample_mask_in(&b), bits, false);
            break;
        case ArgSemantic::PrimitiveId:
            arg_def = coerce_bits(&b, nir_load_primitive_id(&b), bits, false);
            break;
        case ArgSemantic::Position: {
            if (ep.stage == NVAIR_STAGE_FRAGMENT) {
                nir_variable *v = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "frag_pos");
                v->data.location = VARYING_SLOT_POS;
                v->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
                arg_def = resize_vec(&b, nir_load_var(&b, v), comps);
            } else {
                arg_def = make_zero_def(&b, mod, ty_id);
            }
            break;
        }
        case ArgSemantic::BarycentricCoord: {
            if (ep.stage != NVAIR_STAGE_FRAGMENT ||
                comps != 3u ||
                (bits != 16u && bits != 32u) ||
                !is_float_type(mod, ty_id) ||
                ad->interp_loc != InterpLoc::Center ||
                ad->interp == NVAIR_INTERP_FLAT) {
                err = "invalid fragment barycentric coordinates";
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                arg_def = make_zero_def(&b, mod, ty_id);
                break;
            }
            const auto mode = ad->interp == NVAIR_INTERP_NOPERSPECTIVE ? INTERP_MODE_NOPERSPECTIVE : INTERP_MODE_SMOOTH;
            arg_def = nir_load_barycentric_coord_pixel(&b, 32, mode);
            if (bits == 16u) {
                arg_def = nir_f2f16(&b, arg_def);
            }
            break;
        }
        case ArgSemantic::PointCoord: {
            if (ep.stage == NVAIR_STAGE_FRAGMENT) {
                nir_def *pc = nir_load_point_coord(&b);
                if (bits == 16u) {
                    pc = nir_f2f16(&b, pc);
                }
                arg_def = resize_vec(&b, pc, comps);
            } else {
                arg_def = make_zero_def(&b, mod, ty_id);
            }
            break;
        }
        case ArgSemantic::Layer: {
            nir_variable *v = nir_variable_create(nir, nir_var_shader_in, glsl_uint_type(), "layer");
            v->data.location = VARYING_SLOT_LAYER;
            v->data.interpolation = INTERP_MODE_FLAT;
            arg_def = coerce_bits(&b, nir_load_var(&b, v), bits, false);
            break;
        }
        case ArgSemantic::ViewportIndex: {
            nir_variable *v = nir_variable_create(nir, nir_var_shader_in, glsl_uint_type(), "viewport");
            v->data.location = VARYING_SLOT_VIEWPORT;
            v->data.interpolation = INTERP_MODE_FLAT;
            arg_def = coerce_bits(&b, nir_load_var(&b, v), bits, false);
            break;
        }
        case ArgSemantic::StageInput: {
            if (ad && ad->unused) {
                arg_def = make_zero_def(&b, mod, ty_id);
            } else {
                uint32_t uloc = ad ? ad->user_loc : 0;
                bool is_per_prim = false;
                if (ep.stage == NVAIR_STAGE_FRAGMENT &&
                    ad &&
                    opts &&
                    opts->prev_stage_outputs &&
                    opts->num_prev_stage_outputs > 0) {
                    for (uint32_t pi = 0; pi < opts->num_prev_stage_outputs; ++pi) {
                        const NVAirStageIO &po = opts->prev_stage_outputs[pi];
                        if (!po.is_output) {
                            continue;
                        }
                        const bool match_attr =
                            !ad->attr_name.empty() && po.attr_name[0] != '\0' && ad->attr_name == po.attr_name;
                        const bool match_name =
                            ad->attr_name.empty() && !ad->name.empty() && po.name[0] != '\0' && ad->name == po.name;
                        if (match_attr || match_name) {
                            uloc = po.user_location;
                            is_per_prim = po.is_per_primitive;
                            break;
                        }
                    }
                }
                bool is_interp_ptr = (ad && ad->is_interp_func);
                if (!is_interp_ptr && ep.stage == NVAIR_STAGE_FRAGMENT && ty_id < mod.types.size()) {
                    const AirType &pt = mod.types[ty_id];
                    if (pt.kind == TypeKind::Pointer || pt.kind == TypeKind::OpaquePointer) {
                        is_interp_ptr = true;
                    }
                }
                const glsl_type *gt = nullptr;
                unsigned io_comps = comps;
                const auto scalar = parse_air_io_components(
                    mod, ty_id, ad ? ad->type_name : std::string {}, is_interp_ptr, io_comps, gt);
                nir_variable *v =
                    nir_variable_create(nir, nir_var_shader_in, gt, ad && !ad->name.empty() ? ad->name.c_str() : "in");
                if (ep.stage == NVAIR_STAGE_VERTEX) {
                    v->data.location = VERT_ATTRIB_GENERIC0 + uloc;
                } else {
                    if (uloc >= MAX_VARYING) {
                        err = "Fragment input exceeds varying limit";
                        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                        return;
                    }
                    v->data.location = VARYING_SLOT_VAR0 + uloc;
                    if (is_per_prim) {
                        v->data.per_primitive = true;
                        v->data.interpolation = INTERP_MODE_FLAT;
                        nir->info.per_primitive_inputs |= BITFIELD64_BIT(v->data.location);
                    } else if (ad && ad->interp == NVAIR_INTERP_FLAT) {
                        v->data.interpolation = INTERP_MODE_FLAT;
                    } else if (ad && ad->interp == NVAIR_INTERP_NOPERSPECTIVE) {
                        v->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
                    } else if (!is_interp_ptr && !is_float_type(mod, ty_id)) {
                        v->data.interpolation = INTERP_MODE_FLAT;
                    } else {
                        v->data.interpolation = INTERP_MODE_SMOOTH;
                    }
                    if (!is_per_prim && ad && v->data.interpolation != INTERP_MODE_FLAT) {
                        if (ad->interp_loc == InterpLoc::Centroid) {
                            v->data.centroid = true;
                        } else if (ad->interp_loc == InterpLoc::Sample) {
                            v->data.sample = true;
                            nir->info.fs.uses_sample_qualifier = true;
                            nir->info.fs.uses_sample_shading = true;
                        }
                    }
                    stage_in_vars[vid] = StageInRef {v, 0u, ad, scalar};
                }
                arg_def = is_interp_ptr ? nir_imm_int(&b, 0) : nir_load_var(&b, v);
                if (refl.num_stage_ios < NVAIR_MAX_STAGE_IOS) {
                    NVAirStageIO &io = refl.stage_ios[refl.num_stage_ios++];
                    io.semantic_slot = static_cast<uint32_t>(v->data.location);
                    io.user_location = uloc;
                    io.components = io_comps;
                    io.interp = is_per_prim ? NVAIR_INTERP_FLAT : (ad ? ad->interp : NVAIR_INTERP_SMOOTH);
                    io.is_output = false;
                    io.is_per_primitive = is_per_prim;
                    if (ad) {
                        std::snprintf(io.name, sizeof(io.name), "%s", ad->name.c_str());
                        std::snprintf(io.attr_name, sizeof(io.attr_name), "%s", ad->attr_name.c_str());
                    }
                }
            }
            break;
        }
        default:
            arg_def = make_zero_def(&b, mod, ty_id);
            break;
        }

        if (multi_block) {
            // Match cross_var shape to the lowered argument def (e.g., 32-bit TIC/TSC handles
            // even when LLVM opaque pointers report addrspace(1) 64-bit pointer types).
            create_cross_var_with_shape(vid, arg_def->num_components, arg_def->bit_size, is_float_type(mod, ty_id));
            auto vit = cross_vars.find(vid);
            if (vit != cross_vars.end()) {
                store_var_typed(&b, vit->second, arg_def);
            }
        }
        ssa_map[vid] = arg_def;
    }

    if (ep.stage == NVAIR_STAGE_MESH) {
        for (const auto &od : ep.mesh_vertex_outs) {
            if (od.semantic == OutSemantic::UserOutput && refl.num_stage_ios < NVAIR_MAX_STAGE_IOS) {
                NVAirStageIO &io = refl.stage_ios[refl.num_stage_ios++];
                io.semantic_slot = static_cast<uint32_t>(VARYING_SLOT_VAR0 + od.user_loc);
                io.user_location = od.user_loc;
                io.components = 4;
                io.interp = NVAIR_INTERP_SMOOTH;
                io.is_output = true;
                io.is_per_primitive = false;
                std::snprintf(io.name, sizeof(io.name), "%s", od.name.c_str());
                std::snprintf(io.attr_name, sizeof(io.attr_name), "%s", od.attr_name.c_str());
            }
        }
        for (const auto &od : ep.mesh_prim_outs) {
            if (od.semantic == OutSemantic::UserOutput && refl.num_stage_ios < NVAIR_MAX_STAGE_IOS) {
                NVAirStageIO &io = refl.stage_ios[refl.num_stage_ios++];
                io.semantic_slot = static_cast<uint32_t>(VARYING_SLOT_VAR0 + od.user_loc);
                io.user_location = od.user_loc;
                io.components = 4;
                io.interp = NVAIR_INTERP_FLAT;
                io.is_output = true;
                io.is_per_primitive = true;
                std::snprintf(io.name, sizeof(io.name), "%s", od.name.c_str());
                std::snprintf(io.attr_name, sizeof(io.attr_name), "%s", od.attr_name.c_str());
            }
        }
    }
}

nir_variable *AirToNirConverter::get_or_create_output_var(uint32_t out_idx, uint32_t val_ty) {
    auto it = out_vars.find(out_idx);
    if (it != out_vars.end()) {
        return it->second;
    }
    const AirOutDesc *od = (out_idx < ep.outputs.size()) ? &ep.outputs[out_idx] : nullptr;
    OutSemantic sem = od ? od->semantic : OutSemantic::Unknown;
    if (sem == OutSemantic::Unknown) {
        if (ep.stage == NVAIR_STAGE_VERTEX) {
            sem = (out_idx == 0) ? OutSemantic::Position : OutSemantic::UserOutput;
        } else if (ep.stage == NVAIR_STAGE_FRAGMENT) {
            sem = OutSemantic::RenderTarget;
        }
    }

    const glsl_type *gt = air_type_to_glsl(mod, val_ty);
    int location = VARYING_SLOT_VAR0;
    const char *name = (od && !od->name.empty()) ? od->name.c_str() : "out";

    switch (sem) {
    case OutSemantic::Position:
        gt = glsl_vec4_type();
        location = VARYING_SLOT_POS;
        name = "pos";
        break;
    case OutSemantic::PointSize:
        gt = glsl_float_type();
        location = VARYING_SLOT_PSIZ;
        name = "psiz";
        break;
    case OutSemantic::Layer:
        gt = glsl_uint_type();
        location = VARYING_SLOT_LAYER;
        name = "layer";
        break;
    case OutSemantic::ViewportIndex:
        gt = glsl_uint_type();
        location = VARYING_SLOT_VIEWPORT;
        name = "viewport";
        break;
    case OutSemantic::RenderTarget:
        location = FRAG_RESULT_DATA0 + static_cast<int>(od ? od->index : out_idx);
        break;
    case OutSemantic::Depth:
        gt = glsl_float_type();
        location = FRAG_RESULT_DEPTH;
        refl.writes_depth = true;
        if (od) {
            if (od->depth_qual == DepthQual::Greater) {
                nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_GREATER;
            } else if (od->depth_qual == DepthQual::Less) {
                nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_LESS;
            } else {
                nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
            }
        }
        break;
    case OutSemantic::SampleMask:
        gt = glsl_uint_type();
        location = FRAG_RESULT_SAMPLE_MASK;
        break;
    case OutSemantic::ClipDistance:
    case OutSemantic::CullDistance: {
        const uint32_t inferred =
            od && od->has_explicit_array_size ? od->array_size : value_num_components(mod, val_ty);
        const uint32_t cnt = std::min<uint32_t>(8u, std::max<uint32_t>(1u, inferred));
        if (sem == OutSemantic::ClipDistance) {
            const uint32_t cap = std::min<uint32_t>(8u, std::max<uint32_t>(nir->info.clip_distance_array_size, cnt));
            nir->info.clip_distance_array_size = static_cast<uint8_t>(cap);
            if (nir->info.clip_distance_array_size + nir->info.cull_distance_array_size > 8u) {
                nir->info.cull_distance_array_size = static_cast<uint8_t>(8u - nir->info.clip_distance_array_size);
            }
        } else {
            const uint32_t avail =
                (nir->info.clip_distance_array_size < 8u) ? (8u - nir->info.clip_distance_array_size) : 0u;
            const uint32_t cap = std::min<uint32_t>(avail, std::max<uint32_t>(nir->info.cull_distance_array_size, cnt));
            nir->info.cull_distance_array_size = static_cast<uint8_t>(cap);
        }
        gt = glsl_vec4_type();
        location = VARYING_SLOT_CLIP_DIST0;
        break;
    }
    case OutSemantic::UserOutput:
    default:
        location = VARYING_SLOT_VAR0 + static_cast<int>(od ? od->user_loc : out_idx);
        break;
    }

    nir_variable *v = nir_variable_create(nir, nir_var_shader_out, gt, name);
    v->data.location = location;
    if (sem == OutSemantic::RenderTarget && od && od->blend_index < 2u) {
        v->data.index = od->blend_index;
    }
    out_vars[out_idx] = v;

    if (refl.num_stage_ios < NVAIR_MAX_STAGE_IOS) {
        NVAirStageIO &io = refl.stage_ios[refl.num_stage_ios++];
        io.semantic_slot = static_cast<uint32_t>(location);
        io.user_location = od ? od->user_loc : out_idx;
        io.components = glsl_get_vector_elements(gt);
        io.interp = NVAIR_INTERP_SMOOTH;
        io.is_output = true;
        io.is_per_primitive = false;
        std::snprintf(io.name, sizeof(io.name), "%s", name);
        if (od) {
            std::snprintf(io.attr_name, sizeof(io.attr_name), "%s", od->attr_name.c_str());
        }
    }
    return v;
}

void AirToNirConverter::emit_return_outputs(const AirInst &inst) {
    if (inst.operands.empty() ||
        ep.stage == NVAIR_STAGE_COMPUTE ||
        ep.stage == NVAIR_STAGE_OBJECT ||
        ep.stage == NVAIR_STAGE_MESH) {
        return;
    }
    const uint32_t rv = inst.operands[0];
    const AirValue *v = get_value(mod, &fn, rv);
    const uint32_t rty = v ? v->type_id : inst.type_id;
    auto store_typed_out = [&](nir_variable *ov, nir_def *val) {
        nir_def *d = resize_vec(&b, val, glsl_get_vector_elements(ov->type));
        const unsigned dst_bits = glsl_get_bit_size(ov->type);
        if (d->bit_size != dst_bits) {
            if (glsl_type_is_float(ov->type)) {
                d = nir_f2fN(&b, d, dst_bits);
            } else {
                d = coerce_bits(&b, d, dst_bits, false);
            }
        }
        nir_store_var(&b, ov, d, (1u << d->num_components) - 1u);
    };

    auto to_f32_scalar = [&](nir_def *val) -> nir_def * {
        nir_def *s = resize_vec(&b, val, 1u);
        return (s->bit_size == 32u) ? s : nir_f2f32(&b, s);
    };

    if (is_aggregate_type(mod, rty)) {
        std::vector<uint32_t> leaf_tys;
        flatten_agg_leaves(mod, rty, leaf_tys);
        AggValue av = get_agg_val(rv);

        const AirType &rt = mod.types[rty];
        if (rt.kind == TypeKind::Struct && rt.fields.size() == ep.outputs.size()) {
            uint32_t total_clip = 0u;
            uint32_t total_cull = 0u;
            std::vector<uint32_t> field_leaf_counts(rt.fields.size(), 1u);
            for (size_t fi = 0; fi < rt.fields.size(); ++fi) {
                std::vector<uint32_t> sub_tys;
                flatten_agg_leaves(mod, rt.fields[fi], sub_tys);
                const uint32_t nleaves = static_cast<uint32_t>(std::max<size_t>(1u, sub_tys.size()));
                field_leaf_counts[fi] = nleaves;
                const AirOutDesc &od = ep.outputs[fi];
                if (od.semantic == OutSemantic::ClipDistance || od.semantic == OutSemantic::CullDistance) {
                    const uint32_t type_lanes =
                        (nleaves > 1u) ? nleaves : std::max<uint32_t>(1u, value_num_components(mod, rt.fields[fi]));
                    const uint32_t cnt = od.has_explicit_array_size
                                             ? std::min<uint32_t>(type_lanes, std::max<uint32_t>(1u, od.array_size))
                                             : type_lanes;
                    if (od.semantic == OutSemantic::ClipDistance) {
                        total_clip = std::min<uint32_t>(8u, total_clip + cnt);
                    } else {
                        total_cull = std::min<uint32_t>(8u, total_cull + cnt);
                    }
                }
            }
            if (total_clip + total_cull > 8u) {
                total_cull = 8u - total_clip;
            }

            nir_def *clip_cull_vals[8] {};
            uint32_t clip_cursor = 0u;
            uint32_t cull_cursor = total_clip;
            size_t leaf_idx = 0u;

            for (uint32_t fi = 0u; fi < rt.fields.size(); ++fi) {
                const uint32_t nleaves = field_leaf_counts[fi];
                const AirOutDesc &od = ep.outputs[fi];
                if (od.semantic == OutSemantic::ClipDistance || od.semantic == OutSemantic::CullDistance) {
                    uint32_t &dst_cursor = (od.semantic == OutSemantic::ClipDistance) ? clip_cursor : cull_cursor;
                    const uint32_t dst_limit =
                        (od.semantic == OutSemantic::ClipDistance) ? total_clip : (total_clip + total_cull);
                    for (uint32_t k = 0u; k < nleaves && leaf_idx < av.fields.size(); ++k, ++leaf_idx) {
                        nir_def *fv = av.fields[leaf_idx];
                        if (!fv) {
                            continue;
                        }
                        if (fv->num_components > 1u && nleaves == 1u) {
                            for (unsigned c = 0u; c < fv->num_components && dst_cursor < dst_limit && dst_cursor < 8u;
                                 ++c) {
                                clip_cull_vals[dst_cursor++] = to_f32_scalar(nir_channel(&b, fv, c));
                            }
                        } else if (dst_cursor < dst_limit && dst_cursor < 8u) {
                            clip_cull_vals[dst_cursor++] = to_f32_scalar(fv);
                        }
                    }
                    continue;
                }
                if (nleaves == 1u && leaf_idx < av.fields.size() && leaf_idx < leaf_tys.size()) {
                    nir_variable *ov = get_or_create_output_var(fi, leaf_tys[leaf_idx]);
                    store_typed_out(ov, av.fields[leaf_idx]);
                    ++leaf_idx;
                } else {
                    const bool is_fs_rt =
                        (ep.stage == NVAIR_STAGE_FRAGMENT &&
                         (od.semantic == OutSemantic::RenderTarget || od.semantic == OutSemantic::Unknown));
                    for (uint32_t k = 0u; k < nleaves && leaf_idx < av.fields.size() && leaf_idx < leaf_tys.size();
                         ++k, ++leaf_idx) {
                        if (is_fs_rt && (od.index + k) >= 8u) {
                            continue;
                        }
                        constexpr uint32_t kFieldBase = 1u << 16;
                        const uint32_t key = kFieldBase + (fi << 8) + k;
                        nir_variable *ov = nullptr;
                        auto it = out_vars.find(key);
                        if (it != out_vars.end()) {
                            ov = it->second;
                        } else {
                            ov = nir_variable_create(nir,
                                                     nir_var_shader_out,
                                                     air_type_to_glsl(mod, leaf_tys[leaf_idx]),
                                                     !od.name.empty() ? od.name.c_str() : (is_fs_rt ? "color" : "out"));
                            if (is_fs_rt) {
                                ov->data.location = FRAG_RESULT_DATA0 + static_cast<int>(od.index + k);
                                if (od.blend_index < 2u) {
                                    ov->data.index = od.blend_index;
                                }
                            } else {
                                ov->data.location = VARYING_SLOT_VAR0 + static_cast<int>(od.user_loc + k);
                            }
                            out_vars[key] = ov;
                        }
                        store_typed_out(ov, av.fields[leaf_idx]);
                    }
                }
            }

            const uint32_t total_planes = total_clip + total_cull;
            if (total_planes > 0u) {
                nir->info.clip_distance_array_size = static_cast<uint8_t>(total_clip);
                nir->info.cull_distance_array_size = static_cast<uint8_t>(total_cull);
                for (uint32_t vec_idx = 0u; vec_idx < 2u; ++vec_idx) {
                    const uint32_t base = vec_idx * 4u;
                    if (base >= total_planes) {
                        break;
                    }
                    constexpr uint32_t kVectorBase = 2u << 16;
                    const uint32_t key = kVectorBase + vec_idx;
                    nir_variable *cv = nullptr;
                    auto it = out_vars.find(key);
                    if (it != out_vars.end()) {
                        cv = it->second;
                    } else {
                        cv = nir_variable_create(
                            nir, nir_var_shader_out, glsl_vec4_type(), vec_idx == 0u ? "clip_cull_0" : "clip_cull_1");
                        cv->data.location = (vec_idx == 0u) ? VARYING_SLOT_CLIP_DIST0 : VARYING_SLOT_CLIP_DIST1;
                        out_vars[key] = cv;
                    }
                    nir_def *ch[4] {};
                    uint32_t wmask = 0u;
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        if (base + c < total_planes && clip_cull_vals[base + c]) {
                            ch[c] = clip_cull_vals[base + c];
                            wmask |= (1u << c);
                        } else {
                            ch[c] = nir_imm_float(&b, 0.0f);
                        }
                    }
                    if (wmask != 0u) {
                        nir_store_var(&b, cv, nir_vec(&b, ch, 4u), wmask);
                    }
                }
            }
        } else {
            for (uint32_t fi = 0; fi < leaf_tys.size() && fi < av.fields.size(); ++fi) {
                nir_variable *ov = get_or_create_output_var(fi, leaf_tys[fi]);
                store_typed_out(ov, av.fields[fi]);
            }
        }
    } else {
        nir_variable *ov = get_or_create_output_var(0, rty);
        store_typed_out(ov, get_val(rv));
    }

    if (ep.stage == NVAIR_STAGE_VERTEX && opts && opts->gl_point_size_slot) {
        // Fixed GL state overrides even an explicit gl_PointSize assignment.
        const uint32_t offset = (opts->gl_point_size_slot - 1u) * sizeof(float[4]);
        nir_def *size = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_BUFFER_SIZES_OFFSET), 4);
        nir_def *base = emit_ldc(&b, 1, 64, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_BUFFERS_OFFSET), 8);
        nir_if *bound = nir_push_if(&b, nir_uge_imm(&b, size, offset + sizeof(float)));
        nir_def *value = emit_load_global(&b, 1, 32, nir_iadd_imm(&b, base, offset), alignof(float), true);
        nir_push_else(&b, bound);
        nir_def *fallback = nir_imm_float(&b, 1.0f);
        nir_pop_if(&b, bound);
        nir_variable *ps = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PSIZ);
        if (!ps) {
            ps = nir_variable_create(nir, nir_var_shader_out, glsl_float_type(), "psiz");
            ps->data.location = VARYING_SLOT_PSIZ;
        }
        nir_store_var(&b, ps, nir_if_phi(&b, value, fallback), 1u);
    }
}

nir_intrinsic_op AirToNirConverter::interpolation_op(const AirInst &inst,
                                                     std::string_view name,
                                                     const StageInRef &ref) const {
    if (!ref.var ||
        !ref.input ||
        ref.var->data.per_primitive ||
        ref.var->data.interpolation == INTERP_MODE_FLAT ||
        inst.type_id >= mod.types.size())
        return nir_num_intrinsics;
    auto operand_type = [&](size_t index) -> const AirType * {
        if (index >= inst.operands.size())
            return nullptr;
        const auto *v = get_value(mod, &fn, inst.operands[index]);
        return v && v->type_id < mod.types.size() ? &mod.types[v->type_id] : nullptr;
    };
    const auto *input = operand_type(1);
    if (!input)
        return nir_num_intrinsics;
    const auto &result = mod.types[inst.type_id];
    if (input->kind == TypeKind::Pointer || input->kind == TypeKind::OpaquePointer) {
        if (input->addrspace != kAddrSpaceDevice || !ref.input->is_interp_func)
            return nir_num_intrinsics;
    } else {
        // GL-AIR also has value overloads fed by a load of the original varying.
        auto def = def_inst_map.find(inst.operands[1]);
        if (input != &result ||
            def == def_inst_map.end() ||
            def->second->op != InstOp::Load ||
            def->second->operands.empty())
            return nir_num_intrinsics;
        const auto *ptr = get_value(mod, &fn, def->second->operands.front());
        if (!ptr || ptr->type_id >= mod.types.size() || mod.types[ptr->type_id].addrspace != kAddrSpaceDevice)
            return nir_num_intrinsics;
    }
    const bool vector = result.kind == TypeKind::Vector;
    const uint64_t count = vector ? result.num_elems : 1u;
    static constexpr std::string_view fp16[] {".f16", ".v2f16", ".v3f16", ".v4f16"};
    static constexpr std::string_view fp32[] {".f32", ".v2f32", ".v3f32", ".v4f32"};
    if ((vector && (count < 2 || result.elem_type >= mod.types.size())) ||
        count > std::size(fp32) ||
        count + ref.comp_offset > glsl_get_components(ref.var->type))
        return nir_num_intrinsics;
    const auto scalar = vector ? mod.types[result.elem_type].kind : result.kind;
    if ((scalar != TypeKind::Half && scalar != TypeKind::Float) ||
        (ref.scalar != TypeKind::Void && scalar != ref.scalar))
        return nir_num_intrinsics;
    const auto suffix = scalar == TypeKind::Half ? fp16[count - 1] : fp32[count - 1];
    if (!name.ends_with(suffix))
        return nir_num_intrinsics;
    name.remove_suffix(suffix.size());
    // GL-AIR appends the exact stage input attribute to the center overload.
    if (name.starts_with("air.interpolate_center_") &&
        ref.input->attr_name.starts_with("user(") &&
        name.ends_with(ref.input->attr_name))
        name.remove_suffix(ref.input->attr_name.size());
    const std::string_view mode =
        ref.var->data.interpolation == INTERP_MODE_NOPERSPECTIVE ? "_no_perspective" : "_perspective";
    if (!name.ends_with(mode))
        return nir_num_intrinsics;
    name.remove_suffix(mode.size());
    if (inst.operands.size() == 2) {
        if (name == "air.interpolate_center")
            return nir_intrinsic_load_barycentric_pixel;
        if (name == "air.interpolate_centroid")
            return nir_intrinsic_load_barycentric_centroid;
    } else if (inst.operands.size() == 3) {
        const auto *extra = operand_type(2);
        if (!extra)
            return nir_num_intrinsics;
        if (name == "air.interpolate_sample" && extra->kind == TypeKind::Integer && extra->bit_width == 32)
            return nir_intrinsic_load_barycentric_at_sample;
        if (name == "air.interpolate_offset" &&
            extra->kind == TypeKind::Vector &&
            extra->num_elems == 2 &&
            extra->elem_type < mod.types.size() &&
            mod.types[extra->elem_type].kind == TypeKind::Float)
            return nir_intrinsic_load_barycentric_at_offset;
    }
    return nir_num_intrinsics;
}

bool AirToNirConverter::lower_graphics_call(const AirInst &inst, const std::string &cname) {
    auto arg = [&](size_t idx) -> nir_def * {
        if (idx + 1 < inst.operands.size()) {
            return get_val(inst.operands[idx + 1]);
        }
        return nir_imm_int(&b, 0);
    };

    if (cname.find("air.get_vertex_id") == 0) {
        nir_def *vid = (ep.stage == NVAIR_STAGE_VERTEX) ? nir_load_vertex_id(&b) : nir_imm_int(&b, 0);
        bind_val(inst.result_val, coerce_bits(&b, vid, scalar_bit_size(mod, inst.type_id), false));
        return true;
    }
    if (cname.find("air.get_instance_id") == 0) {
        nir_def *iid = (ep.stage == NVAIR_STAGE_VERTEX) ? nir_load_instance_id(&b) : nir_imm_int(&b, 0);
        bind_val(inst.result_val, coerce_bits(&b, iid, scalar_bit_size(mod, inst.type_id), false));
        return true;
    }

    if (cname == "air.discard_fragment") {
        refl.uses_discard = true;
        emit_demote(&b);
        return true;
    }
    if (cname == "air.simd_is_helper_thread" || cname.find("air.is_helper_invocation") == 0) {
        nir_def *helper =
            (ep.stage == NVAIR_STAGE_FRAGMENT) ? nir_is_helper_invocation(&b, 1) : nir_imm_bool(&b, false);
        bind_val(inst.result_val, coerce_bits(&b, helper, scalar_bit_size(mod, inst.type_id), false));
        return true;
    }
    if (cname.find("air.get_sample_position") == 0) {
        nir_def *sp = nullptr;
        if (ep.stage != NVAIR_STAGE_FRAGMENT) {
            sp = nir_imm_vec2(&b, 0.5f, 0.5f);
        } else if (inst.operands.size() >= 2) {
            nir_def *sid = nir_iand_imm(&b, coerce_bits(&b, arg(0), 32, false), NV_ROOT_CBUF_SAMPLE_LOCS_COUNT - 1u);
            nir_def *off = nir_iadd_imm(&b, sid, static_cast<int>(NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET));
            nir_def *raw = nir_u2u32(&b, emit_ldc(&b, 1, 8, NV_ROOT_CBUF_INDEX, off, 1));
            constexpr unsigned kCoordinateBits = 4;
            constexpr unsigned kSubpixels = 1u << kCoordinateBits;
            nir_def *sx = nir_fmul_imm(&b, nir_i2f32(&b, nir_iand_imm(&b, raw, kSubpixels - 1)), 1.0 / kSubpixels);
            nir_def *sy = nir_fmul_imm(&b, nir_i2f32(&b, nir_ushr_imm(&b, raw, kCoordinateBits)), 1.0 / kSubpixels);
            sp = nir_vec2(&b, sx, sy);
        } else {
            sp = nir_load_sample_pos(&b);
        }
        const unsigned dst_bits = scalar_bit_size(mod, inst.type_id);
        if (dst_bits != 32u) {
            sp = nir_f2fN(&b, sp, dst_bits);
        }
        bind_val(inst.result_val, resize_vec(&b, sp, value_num_components(mod, inst.type_id)));
        return true;
    }
    if (cname.starts_with("air.interpolate_")) {
        const auto it = inst.operands.size() >= 2 ? stage_in_vars.find(inst.operands[1]) : stage_in_vars.end();
        const auto op = ep.stage == NVAIR_STAGE_FRAGMENT && it != stage_in_vars.end()
                            ? interpolation_op(inst, cname, it->second)
                            : nir_num_intrinsics;
        if (op == nir_num_intrinsics) {
            err = "invalid or unresolved fragment input for " + cname;
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            return true;
        }
        const auto dst_comps = value_num_components(mod, inst.type_id);
        const auto dst_bits = scalar_bit_size(mod, inst.type_id);
        nir_variable *iv = it->second.var;
        const uint32_t comp_off = it->second.comp_offset;
        nir_intrinsic_instr *bi = nir_intrinsic_instr_create(nir, op);
        if (op == nir_intrinsic_load_barycentric_at_sample) {
            bi->src[0] = nir_src_for_ssa(nir_iand_imm(&b, arg(1), NV_ROOT_CBUF_SAMPLE_LOCS_COUNT - 1u));
        } else if (op == nir_intrinsic_load_barycentric_at_offset) {
            // AIR offsets are relative to the pixel origin, NIR offsets to the center.
            bi->src[0] = nir_src_for_ssa(nir_fadd_imm(&b, arg(1), -0.5));
        }
        nir_intrinsic_set_interp_mode(bi, iv->data.interpolation);
        nir_def_init(&bi->instr, &bi->def, 2, 32);
        nir_builder_instr_insert(&b, &bi->instr);
        nir_def *bary = &bi->def;
        nir_intrinsic_instr *ld = nir_intrinsic_instr_create(nir, nir_intrinsic_load_interpolated_input);
        ld->num_components = static_cast<uint8_t>(dst_comps);
        ld->src[0] = nir_src_for_ssa(bary);
        ld->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
        nir_intrinsic_set_base(ld, 0);
        nir_intrinsic_set_component(ld, comp_off);
        nir_intrinsic_set_dest_type(ld, nir_type_float32);
        nir_io_semantics sem {};
        sem.location = static_cast<unsigned>(iv->data.location);
        sem.num_slots = 1;
        nir_intrinsic_set_io_semantics(ld, sem);
        nir_def_init(&ld->instr, &ld->def, dst_comps, 32);
        nir_builder_instr_insert(&b, &ld->instr);
        nir->info.inputs_read |= BITFIELD64_BIT(iv->data.location);
        nir_def *res = &ld->def;
        if (dst_bits != 32u) {
            res = nir_f2fN(&b, res, dst_bits);
        }
        bind_val(inst.result_val, res);
        return true;
    }

    auto emit_mesh_store =
        [&](bool is_per_prim, int slot, uint32_t component, nir_def *vtx_or_prim, nir_def *val, nir_alu_type src_type) {
            nir_def *sv = val;
            if (sv->bit_size == 1) {
                sv = nir_b2i32(&b, sv);
            } else if (sv->bit_size == 64) {
                sv = nir_bitcast_vector(&b, sv, 32);
            }
            const nir_intrinsic_op op =
                is_per_prim ? nir_intrinsic_store_per_primitive_output : nir_intrinsic_store_per_vertex_output;
            nir_intrinsic_instr *st = nir_intrinsic_instr_create(nir, op);
            st->num_components = sv->num_components;
            st->src[0] = nir_src_for_ssa(sv);
            st->src[1] = nir_src_for_ssa(coerce_bits(&b, vtx_or_prim, 32, false));
            st->src[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
            nir_intrinsic_set_base(st, 0);
            nir_intrinsic_set_component(st, component);
            nir_intrinsic_set_write_mask(st, (1u << sv->num_components) - 1u);
            nir_intrinsic_set_src_type(st, src_type);
            nir_io_semantics sem {};
            sem.location = static_cast<unsigned>(slot);
            sem.num_slots = 1;
            nir_intrinsic_set_io_semantics(st, sem);
            nir_builder_instr_insert(&b, &st->instr);
            nir->info.outputs_written |= BITFIELD64_BIT(slot);
            if (is_per_prim) {
                nir->info.per_primitive_outputs |= BITFIELD64_BIT(slot);
            }
        };

    if (cname.find("air.set_threadgroups_per_grid") == 0 && inst.operands.size() >= 2) {
        const size_t grid_arg = (inst.operands.size() >= 3) ? 1u : 0u;
        nir_def *g = resize_vec(&b, coerce_bits(&b, arg(grid_arg), 32, false), 3);
        nir_intrinsic_instr *lm = nir_intrinsic_instr_create(nir, nir_intrinsic_launch_mesh_workgroups);
        lm->src[0] = nir_src_for_ssa(g);
        nir_builder_instr_insert(&b, &lm->instr);
        return true;
    }
    if (cname == "air.set_primitive_count_mesh" && inst.operands.size() >= 3) {
        nir_intrinsic_instr *m = nir_intrinsic_instr_create(nir, nir_intrinsic_set_vertex_and_primitive_count);
        m->src[0] = nir_src_for_ssa(nir_imm_int(&b, static_cast<int>(nir->info.mesh.max_vertices_out)));
        m->src[1] = nir_src_for_ssa(coerce_bits(&b, arg(1), 32, false));
        m->src[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
        nir_builder_instr_insert(&b, &m->instr);
        return true;
    }
    if (cname.find("air.set_mesh_properties") == 0 && inst.operands.size() >= 3) {
        nir_intrinsic_instr *m = nir_intrinsic_instr_create(nir, nir_intrinsic_set_vertex_and_primitive_count);
        m->src[0] = nir_src_for_ssa(coerce_bits(&b, arg(0), 32, false));
        m->src[1] = nir_src_for_ssa(coerce_bits(&b, arg(1), 32, false));
        m->src[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
        nir_builder_instr_insert(&b, &m->instr);
        return true;
    }
    if (cname == "air.set_position_mesh" && inst.operands.size() >= 4) {
        emit_mesh_store(false, VARYING_SLOT_POS, 0, arg(1), resize_vec(&b, arg(2), 4), nir_type_float32);
        return true;
    }
    if (cname == "air.set_point_size_mesh" && inst.operands.size() >= 4) {
        emit_mesh_store(false, VARYING_SLOT_PSIZ, 0, arg(1), arg(2), nir_type_float32);
        return true;
    }
    if (cname == "air.set_clip_distance_mesh" && inst.operands.size() >= 5) {
        const AirValue *cv_idx = get_value(mod, &fn, inst.operands[2]);
        const uint32_t cidx =
            (cv_idx && cv_idx->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(cv_idx->int_val) : 0u;
        if (cidx < 8u) {
            const int slot = (cidx < 4u) ? VARYING_SLOT_CLIP_DIST0 : VARYING_SLOT_CLIP_DIST1;
            const uint8_t needed = static_cast<uint8_t>(cidx + 1u);
            if (needed > nir->info.clip_distance_array_size) {
                nir->info.clip_distance_array_size = needed;
            }
            emit_mesh_store(false, slot, cidx & 3u, arg(2), arg(3), nir_type_float32);
        }
        return true;
    }
    if (cname.find("air.set_vertex_data_mesh") == 0 && inst.operands.size() >= 5) {
        const AirValue *av_idx = get_value(mod, &fn, inst.operands[2]);
        const uint32_t aidx =
            (av_idx && av_idx->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(av_idx->int_val) : 0u;
        uint32_t uloc = aidx;
        for (const auto &od : ep.mesh_vertex_outs) {
            if (od.semantic == OutSemantic::UserOutput && od.index == aidx) {
                uloc = od.user_loc;
                break;
            }
        }
        const AirValue *val_v = get_value(mod, &fn, inst.operands[4]);
        const bool is_f = (val_v && is_float_type(mod, val_v->type_id)) ||
                          cname.find("f32") != std::string::npos ||
                          cname.find("f16") != std::string::npos;
        emit_mesh_store(false,
                        VARYING_SLOT_VAR0 + static_cast<int>(uloc),
                        0,
                        arg(2),
                        arg(3),
                        is_f ? nir_type_float32 : nir_type_uint32);
        return true;
    }
    if (cname.find("air.set_primitive_data_mesh") == 0 && inst.operands.size() >= 5) {
        const AirValue *av_idx = get_value(mod, &fn, inst.operands[2]);
        const uint32_t aidx =
            (av_idx && av_idx->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(av_idx->int_val) : 0u;
        uint32_t uloc = aidx;
        for (const auto &od : ep.mesh_prim_outs) {
            if (od.semantic == OutSemantic::UserOutput && od.index == aidx) {
                uloc = od.user_loc;
                break;
            }
        }
        const AirValue *val_v = get_value(mod, &fn, inst.operands[4]);
        const bool is_f = (val_v && is_float_type(mod, val_v->type_id)) ||
                          cname.find("f32") != std::string::npos ||
                          cname.find("f16") != std::string::npos;
        emit_mesh_store(true,
                        VARYING_SLOT_VAR0 + static_cast<int>(uloc),
                        0,
                        arg(2),
                        arg(3),
                        is_f ? nir_type_float32 : nir_type_uint32);
        return true;
    }
    if (cname.find("air.set_render_target_array_index_mesh") == 0 && inst.operands.size() >= 4) {
        emit_mesh_store(true, VARYING_SLOT_LAYER, 0, arg(1), coerce_bits(&b, arg(2), 32, false), nir_type_uint32);
        return true;
    }
    if (cname.find("air.set_viewport_array_index_mesh") == 0 && inst.operands.size() >= 4) {
        emit_mesh_store(true, VARYING_SLOT_VIEWPORT, 0, arg(1), coerce_bits(&b, arg(2), 32, false), nir_type_uint32);
        return true;
    }
    if (cname.find("air.set_cull_primitive_mesh") == 0 && inst.operands.size() >= 4) {
        emit_mesh_store(
            true, VARYING_SLOT_CULL_PRIMITIVE, 0, arg(1), coerce_bits(&b, arg(2), 32, false), nir_type_uint32);
        return true;
    }
    if (cname == "air.set_index_mesh" && inst.operands.size() >= 4) {
        const uint32_t vpp = mesa_vertices_per_prim(nir->info.mesh.primitive_type);
        nir_def *idx_pos = coerce_bits(&b, arg(1), 32, false);
        nir_def *vtx_i = coerce_bits(&b, arg(2), 32, false);
        auto store_prim_lane = [&](nir_def *prim_idx, uint32_t lane) {
            nir_def *ch[3] {vtx_i, vtx_i, vtx_i};
            nir_def *vec = (vpp == 1u) ? vtx_i : nir_vec(&b, ch, vpp);
            nir_intrinsic_instr *st = nir_intrinsic_instr_create(nir, nir_intrinsic_store_per_primitive_output);
            st->num_components = static_cast<uint8_t>(vpp);
            st->src[0] = nir_src_for_ssa(vec);
            st->src[1] = nir_src_for_ssa(prim_idx);
            st->src[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
            nir_intrinsic_set_base(st, 0);
            nir_intrinsic_set_component(st, 0);
            nir_intrinsic_set_write_mask(st, 1u << lane);
            nir_intrinsic_set_src_type(st, nir_type_uint32);
            nir_io_semantics sem {};
            sem.location = VARYING_SLOT_PRIMITIVE_INDICES;
            sem.num_slots = 1;
            nir_intrinsic_set_io_semantics(st, sem);
            nir_builder_instr_insert(&b, &st->instr);
            nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_PRIMITIVE_INDICES);
            nir->info.per_primitive_outputs |= BITFIELD64_BIT(VARYING_SLOT_PRIMITIVE_INDICES);
        };
        const AirValue *pv_pos = get_value(mod, &fn, inst.operands[2]);
        if (vpp == 1u) {
            store_prim_lane(idx_pos, 0u);
        } else if (pv_pos && (pv_pos->kind == ValueKind::ConstInt || pv_pos->kind == ValueKind::ConstNull)) {
            const uint32_t cpos = (pv_pos->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(pv_pos->int_val) : 0u;
            store_prim_lane(nir_imm_int(&b, static_cast<int>(cpos / vpp)), cpos % vpp);
        } else {
            nir_def *prim = nir_udiv_imm(&b, idx_pos, vpp);
            nir_def *rem = nir_umod_imm(&b, idx_pos, vpp);
            nir_push_if(&b, nir_ieq_imm(&b, rem, 0));
            store_prim_lane(prim, 0u);
            nir_push_else(&b, nullptr);
            if (vpp == 2u) {
                store_prim_lane(prim, 1u);
            } else {
                nir_push_if(&b, nir_ieq_imm(&b, rem, 1));
                store_prim_lane(prim, 1u);
                nir_push_else(&b, nullptr);
                store_prim_lane(prim, 2u);
                nir_pop_if(&b, nullptr);
            }
            nir_pop_if(&b, nullptr);
        }
        return true;
    }

    return false;
}

}
