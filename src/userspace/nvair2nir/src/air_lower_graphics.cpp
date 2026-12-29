//
// air_lower_graphics.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"
#include "nvair2nir/binding_types.hpp"

#include "compiler/nir/nir_format_convert.h"
#include "util/format/u_format.h"

#include <cctype>
#include <string_view>

namespace nvair {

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

struct StageIOType {
    TypeKind scalar;
    const glsl_type *type;
};

static StageIOType named_stage_io_type(const std::string &type_name) {
    std::string spec = type_name;
    const size_t lt = spec.find('<');
    if (lt != std::string::npos) {
        const size_t gt = spec.find('>', lt + 1);
        const size_t comma = spec.find(',', lt + 1);
        const size_t end = std::min(gt, comma);
        spec = spec.substr(lt + 1, end != std::string::npos ? end - (lt + 1) : std::string::npos);
    }

    struct Element {
        const char *metal;
        const char *air;
        TypeKind kind;
        glsl_base_type storage;
    };
    static constexpr Element elements[] {
        {"char", "i8", TypeKind::Integer, GLSL_TYPE_INT8},
        {"uchar", "u8", TypeKind::Integer, GLSL_TYPE_UINT8},
        {"short", "i16", TypeKind::Integer, GLSL_TYPE_INT16},
        {"ushort", "u16", TypeKind::Integer, GLSL_TYPE_UINT16},
        {"int", "i32", TypeKind::Integer, GLSL_TYPE_INT},
        {"uint", "u32", TypeKind::Integer, GLSL_TYPE_UINT},
        {"float", "f32", TypeKind::Float, GLSL_TYPE_FLOAT},
        {"half", "f16", TypeKind::Half, GLSL_TYPE_FLOAT16},
    };
    const unsigned max_components = glsl_get_components(glsl_vec4_type());
    for (const auto &element : elements) {
        for (unsigned width = 1; width <= max_components; ++width) {
            const auto suffix = width == 1 ? std::string {} : std::to_string(width);
            const auto metal = element.metal + suffix;
            const auto air = width == 1 ? std::string(element.air) : "v" + suffix + element.air;
            if (!has_ident_token(spec, metal.c_str()) && !has_ident_token(spec, air.c_str()))
                continue;
            return {element.kind, glsl_vector_type(element.storage, width)};
        }
    }
    return {TypeKind::Void, spec.empty() ? glsl_vec4_type() : glsl_float_type()};
}

static StageIOType stage_input_type(const AirModule &mod, uint32_t ty, bool indirect, const AirArgDesc *arg) {
    if (indirect)
        ty = ty < mod.types.size() && mod.types[ty].kind == TypeKind::Pointer ? mod.types[ty].elem_type : kInvalidId;
    if (ty < mod.types.size()) {
        const auto &t = mod.types[ty];
        const auto scalar =
            t.kind == TypeKind::Vector && t.elem_type < mod.types.size() ? mod.types[t.elem_type].kind : t.kind;
        if (!indirect || scalar == TypeKind::Integer || is_float_type(mod, ty))
            return {scalar, air_type_to_glsl(mod, ty)};
    }
    return named_stage_io_type(arg ? arg->type_name : std::string {});
}

// Each varying component occupies one word. AIR integer operations interpret its low bits at the logical width.
static const glsl_type *stage_io_storage(const glsl_type *logical, const AirOutDesc *output = nullptr) {
    if (glsl_get_bit_size(logical) >= glsl_get_bit_size(glsl_uint_type()))
        return logical;
    const unsigned components = glsl_get_vector_elements(logical);
    if (glsl_type_is_float_16(logical))
        return glsl_vec_type(components);
    if (output) {
        const auto declared = named_stage_io_type(output->type_name);
        if (declared.scalar == TypeKind::Integer &&
            glsl_get_bit_size(declared.type) == glsl_get_bit_size(logical) &&
            nir_alu_type_get_base_type(nir_get_nir_type_for_glsl_type(declared.type)) == nir_type_int)
            return glsl_vector_type(GLSL_TYPE_INT, components);
    }
    return glsl_vector_type(GLSL_TYPE_UINT, components);
}

static pipe_format stage_format(uint32_t format) {
    switch (format) {
    case NVMTLVertexFormatUChar2:
        return PIPE_FORMAT_R8G8_UINT;
    case NVMTLVertexFormatUChar3:
        return PIPE_FORMAT_R8G8B8_UINT;
    case NVMTLVertexFormatUChar4:
        return PIPE_FORMAT_R8G8B8A8_UINT;
    case NVMTLVertexFormatChar2:
        return PIPE_FORMAT_R8G8_SINT;
    case NVMTLVertexFormatChar3:
        return PIPE_FORMAT_R8G8B8_SINT;
    case NVMTLVertexFormatChar4:
        return PIPE_FORMAT_R8G8B8A8_SINT;
    case NVMTLVertexFormatUChar2Normalized:
        return PIPE_FORMAT_R8G8_UNORM;
    case NVMTLVertexFormatUChar3Normalized:
        return PIPE_FORMAT_R8G8B8_UNORM;
    case NVMTLVertexFormatUChar4Normalized:
        return PIPE_FORMAT_R8G8B8A8_UNORM;
    case NVMTLVertexFormatChar2Normalized:
        return PIPE_FORMAT_R8G8_SNORM;
    case NVMTLVertexFormatChar3Normalized:
        return PIPE_FORMAT_R8G8B8_SNORM;
    case NVMTLVertexFormatChar4Normalized:
        return PIPE_FORMAT_R8G8B8A8_SNORM;
    case NVMTLVertexFormatUShort2:
        return PIPE_FORMAT_R16G16_UINT;
    case NVMTLVertexFormatUShort3:
        return PIPE_FORMAT_R16G16B16_UINT;
    case NVMTLVertexFormatUShort4:
        return PIPE_FORMAT_R16G16B16A16_UINT;
    case NVMTLVertexFormatShort2:
        return PIPE_FORMAT_R16G16_SINT;
    case NVMTLVertexFormatShort3:
        return PIPE_FORMAT_R16G16B16_SINT;
    case NVMTLVertexFormatShort4:
        return PIPE_FORMAT_R16G16B16A16_SINT;
    case NVMTLVertexFormatUShort2Normalized:
        return PIPE_FORMAT_R16G16_UNORM;
    case NVMTLVertexFormatUShort3Normalized:
        return PIPE_FORMAT_R16G16B16_UNORM;
    case NVMTLVertexFormatUShort4Normalized:
        return PIPE_FORMAT_R16G16B16A16_UNORM;
    case NVMTLVertexFormatShort2Normalized:
        return PIPE_FORMAT_R16G16_SNORM;
    case NVMTLVertexFormatShort3Normalized:
        return PIPE_FORMAT_R16G16B16_SNORM;
    case NVMTLVertexFormatShort4Normalized:
        return PIPE_FORMAT_R16G16B16A16_SNORM;
    case NVMTLVertexFormatHalf2:
        return PIPE_FORMAT_R16G16_FLOAT;
    case NVMTLVertexFormatHalf3:
        return PIPE_FORMAT_R16G16B16_FLOAT;
    case NVMTLVertexFormatHalf4:
        return PIPE_FORMAT_R16G16B16A16_FLOAT;
    case NVMTLVertexFormatFloat:
        return PIPE_FORMAT_R32_FLOAT;
    case NVMTLVertexFormatFloat2:
        return PIPE_FORMAT_R32G32_FLOAT;
    case NVMTLVertexFormatFloat3:
        return PIPE_FORMAT_R32G32B32_FLOAT;
    case NVMTLVertexFormatFloat4:
        return PIPE_FORMAT_R32G32B32A32_FLOAT;
    case NVMTLVertexFormatInt:
        return PIPE_FORMAT_R32_SINT;
    case NVMTLVertexFormatInt2:
        return PIPE_FORMAT_R32G32_SINT;
    case NVMTLVertexFormatInt3:
        return PIPE_FORMAT_R32G32B32_SINT;
    case NVMTLVertexFormatInt4:
        return PIPE_FORMAT_R32G32B32A32_SINT;
    case NVMTLVertexFormatUInt:
        return PIPE_FORMAT_R32_UINT;
    case NVMTLVertexFormatUInt2:
        return PIPE_FORMAT_R32G32_UINT;
    case NVMTLVertexFormatUInt3:
        return PIPE_FORMAT_R32G32B32_UINT;
    case NVMTLVertexFormatUInt4:
        return PIPE_FORMAT_R32G32B32A32_UINT;
    case NVMTLVertexFormatInt1010102Normalized:
        return PIPE_FORMAT_R10G10B10A2_SNORM;
    case NVMTLVertexFormatUInt1010102Normalized:
        return PIPE_FORMAT_R10G10B10A2_UNORM;
    case NVMTLVertexFormatUChar4Normalized_BGRA:
        return PIPE_FORMAT_B8G8R8A8_UNORM;
    case NVMTLVertexFormatUChar:
        return PIPE_FORMAT_R8_UINT;
    case NVMTLVertexFormatChar:
        return PIPE_FORMAT_R8_SINT;
    case NVMTLVertexFormatUCharNormalized:
        return PIPE_FORMAT_R8_UNORM;
    case NVMTLVertexFormatCharNormalized:
        return PIPE_FORMAT_R8_SNORM;
    case NVMTLVertexFormatUShort:
        return PIPE_FORMAT_R16_UINT;
    case NVMTLVertexFormatShort:
        return PIPE_FORMAT_R16_SINT;
    case NVMTLVertexFormatUShortNormalized:
        return PIPE_FORMAT_R16_UNORM;
    case NVMTLVertexFormatShortNormalized:
        return PIPE_FORMAT_R16_SNORM;
    case NVMTLVertexFormatHalf:
        return PIPE_FORMAT_R16_FLOAT;
    case NVMTLVertexFormatFloatRG11B10:
        return PIPE_FORMAT_R11G11B10_FLOAT;
    case NVMTLVertexFormatFloatRGB9E5:
        return PIPE_FORMAT_R9G9B9E5_FLOAT;
    default:
        return PIPE_FORMAT_NONE;
    }
}

nir_def *AirToNirConverter::patch_index(nir_def *index,
                                        uint32_t address_offset,
                                        uint32_t count_offset,
                                        uint32_t bytes) {
    auto load = [&](unsigned off, unsigned bits) {
        return emit_ldc(
            &b, 1, bits, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_TG_OFFSETS_OFFSET + off), bits / CHAR_BIT);
    };
    nir_def *base = load(address_offset, 64);
    nir_def *count = load(count_offset, 32);
    return load_stage_index(index, base, count, bytes);
}

nir_def *AirToNirConverter::load_stage_index(nir_def *index, nir_def *base, nir_def *count, unsigned bytes) {
    nir_def *valid = nir_ult(&b, index, count);
    nir_push_if(&b, valid);
    nir_def *offset = nir_umul_2x32_64(&b, index, nir_imm_int(&b, bytes));
    nir_def *value = nir_u2u32(&b, emit_load_global(&b, 1, bytes * CHAR_BIT, nir_iadd(&b, base, offset), bytes, false));
    nir_push_else(&b, nullptr);
    nir_def *fallback = nir_bcsel(&b, nir_ieq_imm(&b, base, 0), index, nir_imm_int(&b, -1));
    nir_pop_if(&b, nullptr);
    return nir_if_phi(&b, value, fallback);
}

nir_def *AirToNirConverter::grid_attribute_index(const NVAirStageAttribute &attr) {
    const auto &layout = *opts->stage_input;
    const bool indexed = attr.step == NVAIR_STEP_INDEXED_X || attr.step == NVAIR_STEP_INDEXED_Y;
    const unsigned axis = attr.step == NVAIR_STEP_GRID_Y || attr.step == NVAIR_STEP_INDEXED_Y;
    auto root = [&](unsigned offset, unsigned bits = 32) {
        return emit_ldc(&b, 1, bits, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, offset), bits / CHAR_BIT);
    };
    nir_def *region = root(NV_ROOT_CBUF_STAGE_REGION_VA_OFFSET, 64);
    nir_push_if(&b, nir_ine_imm(&b, region, 0));
    auto field = [&](unsigned i) {
        return emit_load_global(
            &b, 1, 32, nir_iadd_imm(&b, region, (i + axis) * sizeof(uint32_t)), sizeof(uint32_t), false);
    };
    // The indirect Metal argument contains two uint3 vectors. Only X and Y can step attributes.
    nir_def *indirect = nir_vec2(&b, field(0), field(3));
    nir_push_else(&b, nullptr);
    auto direct = [&](unsigned i) { return root(NV_ROOT_CBUF_STAGE_REGION_OFFSET + (i + axis) * sizeof(uint32_t)); };
    nir_def *bounds = nir_vec2(&b, direct(0), direct(2));
    nir_pop_if(&b, nullptr);
    nir_def *range = nir_if_phi(&b, indirect, bounds);
    nir_def *origin = nir_channel(&b, range, 0);
    nir_def *size = nir_channel(&b, range, 1);
    nir_def *grid = nir_channel(&b, global_position(), axis);
    nir_def *index = nir_umin(&b, nir_udiv_imm(&b, grid, attr.step_rate), nir_iadd_imm(&b, size, -1));
    if (indexed) {
        const unsigned slot = layout.index_buffer;
        refl.stage_input_buffer_mask |= 1u << slot;
        nir_def *base = root(NV_ROOT_CBUF_BUFFERS_OFFSET + slot * sizeof(uint64_t), 64);
        nir_def *length = root(NV_ROOT_CBUF_BUFFER_SIZES_OFFSET + slot * sizeof(uint32_t));
        index = load_stage_index(index, base, nir_udiv_imm(&b, length, layout.index_bytes), layout.index_bytes);
    }
    return nir_uadd_sat(&b, index, origin);
}

nir_def *AirToNirConverter::fetch_attribute(const AirArgDesc &field, uint32_t type, nir_def *point) {
    const unsigned bits = scalar_bit_size(mod, type);
    const unsigned lanes = value_num_components(mod, type);
    auto invalid = [&]() {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Invalid stage attribute " + std::to_string(field.location_index);
        return make_zero_def(&b, mod, type);
    };
    if (field.disabled)
        return make_zero_def(&b, mod, type);
    const bool compute = ep.stage == NVAIR_STAGE_COMPUTE;
    if ((!patch_ids && !compute) ||
        !opts ||
        !opts->stage_input ||
        field.location_index >= NV_ROOT_CBUF_MAX_BUFFERS ||
        !field.has_location ||
        !lanes ||
        lanes > 4 ||
        (bits != 16 && bits != 32))
        return invalid();
    const auto &attr = opts->stage_input->attributes[field.location_index];
    const auto format = stage_format(attr.format);
    if (format == PIPE_FORMAT_NONE ||
        attr.buffer >= NV_ROOT_CBUF_MAX_BUFFERS ||
        !attr.step_rate ||
        (compute ? attr.step < NVAIR_STEP_GRID_X || attr.step > NVAIR_STEP_INDEXED_Y
                 : attr.step != (point ? NVAIR_STEP_CONTROL_POINT : NVAIR_STEP_PATCH)) ||
        (attr.step >= NVAIR_STEP_INDEXED_X && (opts->stage_input->index_buffer >= NV_ROOT_CBUF_MAX_BUFFERS ||
                                               (opts->stage_input->index_bytes != sizeof(uint16_t) &&
                                                opts->stage_input->index_bytes != sizeof(uint32_t)))) ||
        util_format_is_pure_integer(format) == is_float_type(mod, type))
        return invalid();
    const unsigned size = util_format_get_blocksize(format);
    if (!size || size > 16 || attr.offset > UINT32_MAX - size)
        return invalid();
    nir_def *index;
    if (compute) {
        refl.stage_input_buffer_mask |= 1u << attr.buffer;
        index = grid_attribute_index(attr);
    } else {
        index = nir_udiv_imm(&b, point ? point : nir_channel(&b, patch_ids, 0), attr.step_rate);
    }
    const unsigned stride_off = NV_ROOT_CBUF_ATTRIBUTE_STRIDES_OFFSET + attr.buffer * sizeof(uint32_t);
    nir_def *stride = attr.stride == NVAIR_ATTRIBUTE_STRIDE_DYNAMIC
                          ? emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, stride_off), alignof(uint32_t))
                          : nir_imm_int(&b, attr.stride);
    nir_def *offset = nir_umul_2x32_64(&b, index, stride);
    nir_def *base = emit_ldc(&b,
                             1,
                             64,
                             NV_ROOT_CBUF_INDEX,
                             nir_imm_int(&b, NV_ROOT_CBUF_BUFFERS_OFFSET + attr.buffer * sizeof(uint64_t)),
                             8);
    nir_def *length = emit_ldc(&b,
                               1,
                               32,
                               NV_ROOT_CBUF_INDEX,
                               nir_imm_int(&b, NV_ROOT_CBUF_BUFFER_SIZES_OFFSET + attr.buffer * sizeof(uint32_t)),
                               4);
    nir_def *end = nir_iadd_imm(&b, offset, static_cast<int64_t>(attr.offset) + size);
    nir_push_if(&b, nir_uge(&b, nir_u2u64(&b, length), end));
    nir_def *address = nir_iadd_imm(&b, nir_iadd(&b, base, offset), attr.offset);
    nir_def *words[4] {};
    for (unsigned i = 0; i < size; i += sizeof(uint32_t)) {
        const unsigned left = size - i;
        nir_def *at = nir_iadd_imm(&b, address, i);
        nir_def *word = nir_u2u32(&b, emit_load_global(&b, 1, left >= 4 ? 32 : left >= 2 ? 16 : 8, at, 1, false));
        if (left == 3) {
            nir_def *last = emit_load_global(&b, 1, 8, nir_iadd_imm(&b, at, 2), 1, false);
            word = nir_ior(&b, word, nir_ishl_imm(&b, nir_u2u32(&b, last), 16));
        }
        words[i / sizeof(uint32_t)] = word;
    }
    nir_def *packed = nir_vec(&b, words, DIV_ROUND_UP(size, sizeof(uint32_t)));
    nir_def *value = nir_trim_vector(&b, nir_format_unpack_rgba(&b, packed, format), lanes);
    value = is_float_type(mod, type) ? nir_f2fN(&b, value, bits) : nir_u2uN(&b, value, bits);
    nir_push_else(&b, nullptr);
    nir_def *zero = nir_imm_zero(&b, lanes, bits);
    nir_pop_if(&b, nullptr);
    return nir_if_phi(&b, value, zero);
}

void AirToNirConverter::populate_entry_args() {
    refl.stage = ep.stage;
    refl.patch_enabled = ep.patch_enabled;
    refl.patch_points = ep.patch_points;
    refl.patch_quad = ep.patch_quad;
    if (ep.patch_enabled) {
        auto *ids = nir_variable_create(nir, nir_var_shader_in, glsl_uvec2_type(), "patch_ids");
        ids->data.location = VARYING_SLOT_PATCH0;
        ids->data.patch = true;
        nir_def *raw = nir_load_var(&b, ids);
        nir_def *patch = patch_index(nir_channel(&b, raw, 0),
                                     offsetof(NVAirPatchDraw, patches),
                                     offsetof(NVAirPatchDraw, patch_count),
                                     sizeof(uint32_t));
        patch_ids = nir_vec2(&b, patch, nir_channel(&b, raw, 1));
    }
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
        const uint32_t loc = ad ? ad->location_index : i;
        const uint32_t count = ad ? ad->array_size : 1;
        if (ad && ad->disabled && sem != ArgSemantic::Framebuffer) {
            bind_val(vid, unavailable_input(comps, bits));
            continue;
        }
        uint32_t limit = 0;
        switch (sem) {
        case ArgSemantic::Buffer:
        case ArgSemantic::ResourceHandle:
            limit = NV_ROOT_CBUF_MAX_BUFFERS;
            break;
        case ArgSemantic::Texture:
            limit = NV_ROOT_CBUF_MAX_TEXTURES;
            break;
        case ArgSemantic::Sampler:
            limit = NV_ROOT_CBUF_MAX_SAMPLERS;
            break;
        case ArgSemantic::Threadgroup:
            limit = NV_ROOT_CBUF_MAX_TG_BUFFERS;
            break;
        default:
            break;
        }
        if (limit && (loc >= limit || !count || count > limit - loc)) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "AIR binding or array exceeds the stage slot range";
            return;
        }
        const bool binding = limit || sem == ArgSemantic::ObjectPayload;
        if ((binding && refl.num_bindings >= NVAIR_MAX_BINDINGS) ||
            (sem == ArgSemantic::StageInput && refl.num_stage_ios >= NVAIR_MAX_STAGE_IOS)) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "AIR reflection capacity exceeded";
            return;
        }
        auto add_binding = [&]() -> NVAirBinding & {
            auto &rb = refl.bindings[refl.num_bindings++];
            rb.arg_index = i;
            if (ad) {
                rb.unused = ad->unused;
                std::snprintf(rb.name, sizeof(rb.name), "%s", ad->name.c_str());
            }
            return rb;
        };
        const AirParamAttr pa = mod.get_param_attr(fn.param_attr_id, i + 1u);
        const bool resource = sem == ArgSemantic::Texture || sem == ArgSemantic::Sampler;
        const bool read_only =
            ad && (ad->declared_read || (sem == ArgSemantic::Texture && ad->access == NVAIR_ACCESS_SAMPLE));
        if (pa.is_readonly || (read_only && !(resource && pa.is_byval)))
            write_protected_ptrs.insert(vid);
        nir_def *arg_def = nullptr;
        switch (sem) {
        case ArgSemantic::Buffer:
        case ArgSemantic::ResourceHandle: {
            const uint32_t slot = loc;
            if (hw_cbuf_ptrs.count(vid)) {
                arg_def = nir_imm_int(&b, 0);
            } else {
                const uint32_t off = NV_ROOT_CBUF_BUFFERS_OFFSET + slot * sizeof(uint64_t);
                arg_def = emit_ldc(&b, 1, 64, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, off), alignof(uint64_t));
                if (sem == ArgSemantic::ResourceHandle && ad->binding_kind != NVAIR_BINDING_INDIRECT_BUFFER) {
                    // An unbound slot points at the zero page, but Metal exposes a null AS or table as zero.
                    const uint32_t sizeOff = NV_ROOT_CBUF_BUFFER_SIZES_OFFSET + slot * sizeof(uint32_t);
                    auto *size = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, sizeOff), alignof(uint32_t));
                    arg_def = nir_bcsel(&b, nir_ieq_imm(&b, size, 0), nir_imm_int64(&b, 0), arg_def);
                }
            }
            ptr_addrspace[vid] = ad && ad->address_space ? ad->address_space : kAddrSpaceDevice;
            // A vector cast cannot strengthen the alignment of a Metal buffer binding with a byte offset.
            if (ad && sem == ArgSemantic::Buffer && ptr_addrspace[vid] == kAddrSpaceDevice && ad->alignment)
                ptr_max_align[vid] = normalize_align_mul(ad->alignment, CHAR_BIT);
            if (hw_cbuf_ptrs.count(vid)) {
                ptr_known_align[vid] = 16u;
            }
            if (pa.align > 0u) {
                const uint32_t clamped = std::min<uint32_t>(pa.align, get_ptr_max_align(vid));
                ptr_known_align[vid] = std::max(ptr_known_align[vid], clamped);
            }
            const bool direct = ep.stage == NVAIR_STAGE_COMPUTE &&
                                sem == ArgSemantic::Buffer &&
                                ptr_addrspace[vid] == kAddrSpaceDevice &&
                                count == 1;
            std::unordered_set<uint64_t> active_pairs;
            bool ordered = false;
            const bool writable =
                (direct || (pa.is_noalias && !zero_global_writes && ptr_addrspace[vid] != kAddrSpaceConstant)) &&
                fn_param_may_be_written_or_escape(fn, vid, active_pairs, 0, &ordered);
            if (ptr_addrspace[vid] == kAddrSpaceConstant || zero_global_writes || (pa.is_noalias && !writable))
                readonly_ptrs.insert(vid);
            if (direct) {
                if (writable)
                    refl.writable_buffer_mask |= 1u << slot;
                else if (!ordered && !readonly_ptrs.count(vid))
                    refl.disjoint_ro_buffer_mask |= 1u << slot;
            }
            {
                auto &rb = add_binding();
                rb.kind = sem == ArgSemantic::ResourceHandle ? ad->binding_kind : NVAIR_BINDING_BUFFER;
                rb.access = ad ? ad->access : NVAIR_ACCESS_READ_WRITE;
                rb.slot = slot;
                rb.array_size = ad ? ad->array_size : 1;
                rb.address_space = ptr_addrspace[vid];
                rb.elem_size = ad ? ad->elem_size : 0;
                if (ad) {
                    rb.alignment = ad->alignment;
                    if (rb.kind == NVAIR_BINDING_BUFFER) {
                        if (!ad->has_structure)
                            rb.data_type = binding_data_type(ad->type_name);
                        if (!valid_binding_type(rb)) {
                            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                            err = "Invalid AIR buffer layout";
                            return;
                        }
                    }
                }
            }
            break;
        }
        case ArgSemantic::Texture:
        case ArgSemantic::Sampler: {
            const bool texture = sem == ArgSemantic::Texture;
            const auto space = texture ? kAddrSpaceDevice : kAddrSpaceConstant;
            const uint32_t table = texture ? NV_ROOT_CBUF_TEXTURES_OFFSET : NV_ROOT_CBUF_SAMPLERS_OFFSET;
            const uint32_t off = table + loc * sizeof(uint32_t);
            auto handle = [&](uint32_t element) {
                auto *address = nir_imm_int(&b, off + element * sizeof(uint32_t));
                return emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, address, sizeof(uint32_t));
            };
            if (pa.is_byval) {
                const auto *ptr = is_pointer_type(mod, ty_id) ? &mod.types[ty_id] : nullptr;
                const auto source = pa.byval_type == kInvalidId && ptr ? ptr->elem_type : pa.byval_type;
                const auto *array = source < mod.types.size() ? &mod.types[source] : nullptr;
                if (!ptr ||
                    ptr->addrspace != kAddrSpacePrivate ||
                    (ptr->kind == TypeKind::Pointer && ptr->elem_type != source) ||
                    !array ||
                    array->kind != TypeKind::Array ||
                    array->num_elems != count ||
                    !is_pointer_type(mod, array->elem_type) ||
                    mod.types[array->elem_type].addrspace != space) {
                    fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                    err = "AIR by-value resource array disagrees with its binding";
                    return;
                }
                if (texture && read_only)
                    pointer_facts.values[vid].readonly_texture_array = true;
                ptr_known_align[vid] = alignof(uint64_t);
                if (auto it = hw_cbuf_ptrs.find(vid); it != hw_cbuf_ptrs.end()) {
                    it->second.max_bytes = count * sizeof(uint64_t);
                    it->second.root_offset = off;
                    arg_def = nir_imm_int(&b, 0);
                } else {
                    // A mutable or escaping array needs addressable AIR-sized pointer slots.
                    const auto base = alloc_scratch(sizeof(uint64_t), count, alignof(uint64_t), vid);
                    if (fatal_status != NVAIR_OK)
                        return;
                    arg_def = nir_imm_int(&b, base);
                    for (uint32_t j = 0; j < count; ++j) {
                        auto *dst = nir_imm_int(&b, base + j * sizeof(uint64_t));
                        emit_store_scratch(&b, nir_u2u64(&b, handle(j)), dst, alignof(uint64_t));
                    }
                }
            } else {
                if (count != 1) {
                    fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                    err = "AIR resource array lacks a by-value argument";
                    return;
                }
                arg_def = handle(0);
                (texture ? handle_tex_slot : handle_samp_slot)[vid] = loc;
            }
            auto &rb = add_binding();
            rb.kind = texture ? NVAIR_BINDING_TEXTURE : NVAIR_BINDING_SAMPLER;
            rb.access = texture ? (ad ? ad->access : NVAIR_ACCESS_SAMPLE) : NVAIR_ACCESS_READ;
            rb.slot = loc;
            rb.array_size = count;
            rb.address_space = space;
            if (texture) {
                const auto type = texture_type(ad ? std::string_view(ad->type_name) : std::string_view {});
                rb.texture.shape = binding_index(texture_types, type.shape);
                rb.data_type = binding_data_type(type.element.empty() ? type.shape : type.element);
                rb.texture.is_depth = type.shape.starts_with("depth");
                if (!rb.texture.shape && ty_id < mod.types.size()) {
                    const AirType &pt = mod.types[ty_id];
                    if (pt.kind == TypeKind::Pointer && pt.elem_type < mod.types.size()) {
                        const auto &sn = mod.types[pt.elem_type].name;
                        rb.texture.is_depth |= sn.find("depth2d") != std::string::npos ||
                                               sn.find("depthcube") != std::string::npos ||
                                               sn.find("_depth_") != std::string::npos;
                    }
                }
            }
            break;
        }
        case ArgSemantic::Threadgroup: {
            dynamic_shared = true;
            const uint32_t slot = loc;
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
            {
                auto &rb = add_binding();
                rb.kind = NVAIR_BINDING_THREADGROUP;
                rb.access = NVAIR_ACCESS_READ_WRITE;
                rb.slot = slot;
                rb.array_size = 1;
                rb.address_space = kAddrSpaceThreadgroup;
                if (ad) {
                    rb.alignment = ad->alignment;
                    rb.elem_size = ad->elem_size;
                }
            }
            break;
        }
        case ArgSemantic::ObjectPayload: {
            arg_def = nir_imm_int(&b, 0);
            ptr_addrspace[vid] = kAddrSpaceObjectPayload;
            const uint32_t psz = payload_arg_bytes(ad);
            nir->info.task_payload_size = std::max(nir->info.task_payload_size, psz);
            auto &rb = add_binding();
            rb.kind = NVAIR_BINDING_OBJECT_PAYLOAD;
            rb.access = ep.stage == NVAIR_STAGE_OBJECT ? NVAIR_ACCESS_READ_WRITE : NVAIR_ACCESS_READ;
            rb.array_size = 1;
            rb.address_space = kAddrSpaceObjectPayload;
            rb.elem_size = ad->elem_size;
            rb.alignment = ad->alignment;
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
        case ArgSemantic::ComputeInput:
            if (ep.stage != NVAIR_STAGE_COMPUTE || !ad) {
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                err = "Unexpected compute stage input";
                return;
            }
            arg_def = ad->unused ? make_zero_def(&b, mod, ty_id) : fetch_attribute(*ad, ty_id, nullptr);
            break;
        case ArgSemantic::PatchControlPoints:
        case ArgSemantic::PatchPosition:
        case ArgSemantic::PatchId:
        case ArgSemantic::PatchInput:
            if (!patch_ids) {
                err = "Missing AIR patch declaration";
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                return;
            }
            if (sem == ArgSemantic::PatchPosition)
                arg_def = resize_vec(&b, nir_load_tess_coord(&b), comps);
            else if (sem == ArgSemantic::PatchId)
                arg_def = coerce_bits(&b, nir_channel(&b, patch_ids, 0), bits, false);
            else if (sem == ArgSemantic::PatchInput)
                arg_def = fetch_attribute(*ad, ty_id, nullptr);
            else
                arg_def = nir_imm_int(&b, 0);
            break;
        case ArgSemantic::VertexId:
            if (patch_ids) {
                err = "Vertex ID is unavailable during tessellation evaluation";
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                return;
            }
            arg_def = coerce_bits(&b, nir_load_vertex_id(&b), bits, false);
            break;
        case ArgSemantic::InstanceId: {
            if (patch_ids) {
                arg_def = coerce_bits(&b, nir_channel(&b, patch_ids, 1), bits, false);
                break;
            }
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
        case ArgSemantic::Framebuffer: {
            if (ep.stage != NVAIR_STAGE_FRAGMENT ||
                (!ad->disabled && loc >= NVAIR_MAX_COLOR_TARGETS) ||
                comps > 4 ||
                (bits != 16 && bits != 32)) {
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                err = "Invalid framebuffer input";
                return;
            }
            // Leave a real output read until specialization and dead control flow removal have run.
            nir_io_semantics io {};
            io.location = FRAG_RESULT_DATA0 + (ad->disabled ? 0u : loc);
            io.num_slots = 1;
            io.fb_fetch_output = true;
            _nir_load_output_indices idx {};
            idx.io_semantics = io;
            const bool fp = is_float_type(mod, ty_id);
            idx.dest_type = fp ? nir_type_float32 : nir_type_uint32;
            auto *read = _nir_build_load_output(&b, comps, 32, nir_imm_int(&b, 0), idx);
            arg_def = fp ? convert_float_width(read, bits) : coerce_bits(&b, read, bits, false);
            break;
        }
        case ArgSemantic::BarycentricCoord: {
            if (ep.stage != NVAIR_STAGE_FRAGMENT ||
                comps != 3u ||
                (bits != 16u && bits != 32u) ||
                !is_float_type(mod, ty_id) ||
                ad->interp == NVAIR_INTERP_FLAT) {
                err = "invalid fragment barycentric coordinates";
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                arg_def = make_zero_def(&b, mod, ty_id);
                break;
            }
            const auto mode = ad->interp == NVAIR_INTERP_NOPERSPECTIVE ? INTERP_MODE_NOPERSPECTIVE : INTERP_MODE_SMOOTH;
            switch (ad->interp_loc) {
            case InterpLoc::Sample:
                nir->info.fs.uses_sample_shading = true;
                arg_def = nir_load_barycentric_coord_sample(&b, 32, mode);
                break;
            case InterpLoc::Centroid:
                arg_def = nir_load_barycentric_coord_centroid(&b, 32, mode);
                break;
            case InterpLoc::Center:
                arg_def = nir_load_barycentric_coord_pixel(&b, 32, mode);
                break;
            }
            if (bits == 16u) {
                arg_def = convert_float_width(arg_def, bits);
            }
            break;
        }
        case ArgSemantic::PointCoord: {
            if (ep.stage == NVAIR_STAGE_FRAGMENT) {
                nir_def *pc = nir_load_point_coord(&b);
                if (bits == 16u) {
                    pc = convert_float_width(pc, bits);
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
            const auto kind = ty_id < mod.types.size() ? mod.types[ty_id].kind : TypeKind::Void;
            const bool is_interp_ptr =
                ep.stage == NVAIR_STAGE_FRAGMENT &&
                (kind == TypeKind::Pointer || kind == TypeKind::OpaquePointer || (ad && ad->is_interp_func));
            if (ad && ad->unused) {
                if (is_interp_ptr)
                    stage_in_vars.try_emplace(vid);
                else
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
                const auto [scalar, logical] = stage_input_type(mod, ty_id, is_interp_ptr, ad);
                const unsigned integer_bits = scalar == TypeKind::Integer ? glsl_get_bit_size(logical) : 0u;
                const glsl_type *gt = stage_io_storage(logical);
                nir_variable *v =
                    nir_variable_create(nir, nir_var_shader_in, gt, ad && !ad->name.empty() ? ad->name.c_str() : "in");
                if (uloc >= MAX_VARYING) {
                    err = "Stage input exceeds varying limit";
                    fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                    return;
                }
                if (ep.stage == NVAIR_STAGE_VERTEX) {
                    v->data.location = VERT_ATTRIB_GENERIC0 + uloc;
                } else {
                    v->data.location = VARYING_SLOT_VAR0 + uloc;
                    if (is_per_prim) {
                        v->data.per_primitive = true;
                        v->data.interpolation = INTERP_MODE_FLAT;
                        nir->info.per_primitive_inputs |= BITFIELD64_BIT(v->data.location);
                    } else if (integer_bits || (ad && ad->interp == NVAIR_INTERP_FLAT)) {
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
                    if (is_interp_ptr)
                        stage_in_vars[vid] = StageInRef {v, 0u, ad, scalar, integer_bits};
                }
                if (!is_interp_ptr) {
                    arg_def = nir_load_var(&b, v);
                    if (arg_def->bit_size != bits)
                        arg_def = is_float_type(mod, ty_id) ? convert_float_width(arg_def, bits)
                                                            : coerce_bits(&b, arg_def, bits, false);
                }
                {
                    NVAirStageIO &io = refl.stage_ios[refl.num_stage_ios++];
                    io.semantic_slot = static_cast<uint32_t>(v->data.location);
                    io.user_location = uloc;
                    io.components = glsl_get_vector_elements(gt);
                    io.interp = v->data.interpolation == INTERP_MODE_FLAT ? NVAIR_INTERP_FLAT
                                                                          : (ad ? ad->interp : NVAIR_INTERP_SMOOTH);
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

        if (stage_in_vars.count(vid))
            continue;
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
        for (bool primitive : {false, true}) {
            for (const auto &od : primitive ? ep.mesh_prim_outs : ep.mesh_vertex_outs) {
                if (od.semantic != OutSemantic::UserOutput)
                    continue;
                if (refl.num_stage_ios >= NVAIR_MAX_STAGE_IOS || od.user_loc >= MAX_VARYING) {
                    err = "Mesh output exceeds stage limits";
                    fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                    return;
                }
                const auto [scalar, type] = named_stage_io_type(od.type_name);
                NVAirStageIO &io = refl.stage_ios[refl.num_stage_ios++];
                io.semantic_slot = static_cast<uint32_t>(VARYING_SLOT_VAR0 + od.user_loc);
                io.user_location = od.user_loc;
                io.components = glsl_get_vector_elements(scalar == TypeKind::Void ? glsl_vec4_type() : type);
                io.interp = primitive || scalar == TypeKind::Integer ? NVAIR_INTERP_FLAT : NVAIR_INTERP_SMOOTH;
                io.is_output = true;
                io.is_per_primitive = primitive;
                std::snprintf(io.name, sizeof(io.name), "%s", od.name.c_str());
                std::snprintf(io.attr_name, sizeof(io.attr_name), "%s", od.attr_name.c_str());
            }
        }
    }
}

nir_variable *AirToNirConverter::get_or_create_output_var(uint32_t out_idx, uint32_t val_ty, uint32_t element) {
    auto it = out_vars.find({out_idx, element});
    if (it != out_vars.end()) {
        return it->second;
    }
    const AirOutDesc *od = (out_idx < ep.outputs.size()) ? &ep.outputs[out_idx] : nullptr;
    if (od && od->disabled)
        return nullptr;
    OutSemantic sem = od ? od->semantic : OutSemantic::Unknown;
    if (sem == OutSemantic::Unknown) {
        if (ep.stage == NVAIR_STAGE_VERTEX) {
            sem = (out_idx == 0) ? OutSemantic::Position : OutSemantic::UserOutput;
        } else if (ep.stage == NVAIR_STAGE_FRAGMENT) {
            sem = OutSemantic::RenderTarget;
        }
    }

    const glsl_type *gt = stage_io_storage(air_type_to_glsl(mod, val_ty), od);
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
    case OutSemantic::RenderTarget: {
        constexpr unsigned targets = NVAIR_MAX_COLOR_TARGETS;
        const auto base = od ? od->index : out_idx;
        if (base >= targets || element >= targets - base || (od && od->blend_index > 1u)) {
            err = "Invalid render target or blend index";
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            return nullptr;
        }
        location = FRAG_RESULT_DATA0 + static_cast<int>(base + element);
        break;
    }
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
    case OutSemantic::Stencil:
        gt = glsl_uint_type();
        location = FRAG_RESULT_STENCIL;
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
    default: {
        const auto base = od ? od->user_loc : out_idx;
        if (base >= MAX_VARYING || element >= MAX_VARYING - base) {
            err = "Invalid output varying location";
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            return nullptr;
        }
        location = VARYING_SLOT_VAR0 + static_cast<int>(base + element);
        break;
    }
    }

    nir_variable *v = nir_variable_create(nir, nir_var_shader_out, gt, name);
    v->data.location = location;
    if (sem == OutSemantic::UserOutput && glsl_type_is_integer(gt))
        v->data.interpolation = INTERP_MODE_FLAT;
    if (sem == OutSemantic::RenderTarget && od && od->blend_index < 2u) {
        v->data.index = od->blend_index;
    }
    out_vars[{out_idx, element}] = v;
    const auto user = sem == OutSemantic::UserOutput ? location - VARYING_SLOT_VAR0 : (od ? od->user_loc : out_idx);
    if (sem != OutSemantic::Stencil)
        reflect_output(v, user, od ? od->attr_name.c_str() : "");
    return v;
}

void AirToNirConverter::reflect_output(const nir_variable *v, uint32_t user, const char *attribute) {
    if (refl.num_stage_ios >= NVAIR_MAX_STAGE_IOS) {
        err = "Too many stage inputs and outputs";
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        return;
    }
    NVAirStageIO &io = refl.stage_ios[refl.num_stage_ios++];
    io.semantic_slot = v->data.location;
    io.user_location = user;
    io.components = glsl_get_vector_elements(v->type);
    io.interp = v->data.interpolation == INTERP_MODE_FLAT ? NVAIR_INTERP_FLAT : NVAIR_INTERP_SMOOTH;
    io.is_output = true;
    std::snprintf(io.name, sizeof(io.name), "%s", v->name ? v->name : "");
    std::snprintf(io.attr_name, sizeof(io.attr_name), "%s", attribute);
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
        if (!ov)
            return;
        nir_def *d = resize_vec(&b, val, glsl_get_vector_elements(ov->type));
        const unsigned dst_bits = glsl_get_bit_size(ov->type);
        if (d->bit_size != dst_bits) {
            if (glsl_type_is_float(ov->type)) {
                d = convert_float_width(d, dst_bits);
            } else {
                d = coerce_bits(&b, d, dst_bits, glsl_get_base_type(ov->type) == GLSL_TYPE_INT);
            }
        }
        nir_store_var(&b, ov, d, (1u << d->num_components) - 1u);
    };

    auto to_f32_scalar = [&](nir_def *val) -> nir_def * {
        nir_def *s = resize_vec(&b, val, 1u);
        return convert_float_width(s, nir_alu_type_get_type_size(nir_type_float32));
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
                const uint32_t nleaves =
                    static_cast<uint32_t>(std::max<size_t>(1u, agg_leaf_count(mod, rt.fields[fi])));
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
                if (od.disabled) {
                    leaf_idx += nleaves;
                    continue;
                }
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
                for (uint32_t k = 0; k < nleaves && leaf_idx < av.fields.size() && leaf_idx < leaf_tys.size();
                     ++k, ++leaf_idx) {
                    auto *ov = get_or_create_output_var(fi, leaf_tys[leaf_idx], k);
                    store_typed_out(ov, av.fields[leaf_idx]);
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
                    const std::pair key {kInvalidId, vec_idx};
                    nir_variable *cv = nullptr;
                    auto it = out_vars.find(key);
                    if (it != out_vars.end()) {
                        cv = it->second;
                    } else {
                        cv = nir_variable_create(
                            nir, nir_var_shader_out, glsl_vec4_type(), vec_idx == 0u ? "clip_cull_0" : "clip_cull_1");
                        cv->data.location = (vec_idx == 0u) ? VARYING_SLOT_CLIP_DIST0 : VARYING_SLOT_CLIP_DIST1;
                        out_vars[key] = cv;
                        reflect_output(cv, 0, "");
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
    const unsigned count = ref.checked_components(mod, inst.type_id);
    static constexpr std::string_view fp16[] {".f16", ".v2f16", ".v3f16", ".v4f16"};
    static constexpr std::string_view fp32[] {".f32", ".v2f32", ".v3f32", ".v4f32"};
    if (!count ||
        count > std::size(fp32) ||
        (result.kind == TypeKind::Vector && count < 2) ||
        (ref.scalar != TypeKind::Half && ref.scalar != TypeKind::Float))
        return nir_num_intrinsics;
    const auto suffix = ref.scalar == TypeKind::Half ? fp16[count - 1] : fp32[count - 1];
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

    if (cname.ends_with(".MTL_CONTROL_POINT_FN")) {
        if (!patch_ids ||
            !ep.patch_points ||
            !opts ||
            !opts->stage_input ||
            inst.operands.size() != 3 ||
            inst.type_id >= mod.types.size() ||
            mod.types[inst.type_id].kind != TypeKind::Struct ||
            mod.types[inst.type_id].fields.size() != ep.control_point_fields.size())
            return false;
        const unsigned bytes = opts->stage_input->index_bytes;
        nir_def *cp = arg(0);
        if ((bytes && bytes != sizeof(uint16_t) && bytes != sizeof(uint32_t)) ||
            cp->num_components != 1 ||
            cp->bit_size != 32)
            return false;
        nir_def *patch = nir_channel(&b, patch_ids, 0);
        nir_def *point = nir_iadd(&b, nir_umul_2x32_64(&b, patch, nir_imm_int(&b, ep.patch_points)), nir_u2u64(&b, cp));
        nir_def *valid = nir_iand(&b, nir_ult_imm(&b, cp, ep.patch_points), nir_ult_imm(&b, point, UINT32_MAX));
        point = nir_bcsel(&b, valid, nir_u2u32(&b, point), nir_imm_int(&b, -1));
        if (bytes)
            point = patch_index(point, offsetof(NVAirPatchDraw, points), offsetof(NVAirPatchDraw, point_count), bytes);
        AggValue result;
        const auto &fields = mod.types[inst.type_id].fields;
        for (size_t i = 0; i < fields.size(); ++i)
            result.fields.push_back(fetch_attribute(ep.control_point_fields[i], fields[i], point));
        bind_agg(inst.result_val, result);
        return true;
    }
    if (cname.find("air.get_vertex_id") == 0) {
        if (patch_ids)
            return false;
        nir_def *vid = (ep.stage == NVAIR_STAGE_VERTEX) ? nir_load_vertex_id(&b) : nir_imm_int(&b, 0);
        bind_val(inst.result_val, coerce_bits(&b, vid, scalar_bit_size(mod, inst.type_id), false));
        return true;
    }
    if (cname.find("air.get_instance_id") == 0) {
        nir_def *iid = patch_ids                          ? nir_channel(&b, patch_ids, 1)
                       : (ep.stage == NVAIR_STAGE_VERTEX) ? nir_load_instance_id(&b)
                                                          : nir_imm_int(&b, 0);
        bind_val(inst.result_val, coerce_bits(&b, iid, scalar_bit_size(mod, inst.type_id), false));
        return true;
    }

    if (cname == "air.discard_fragment") {
        refl.uses_discard = true;
        emit_demote(&b);
        return true;
    }
    if (cname == "air.quad_is_helper_thread" ||
        cname == "air.simd_is_helper_thread" ||
        cname.find("air.is_helper_invocation") == 0) {
        nir_def *helper =
            (ep.stage == NVAIR_STAGE_FRAGMENT) ? nir_is_helper_invocation(&b, 1) : nir_imm_bool(&b, false);
        bind_val(inst.result_val, coerce_bits(&b, helper, scalar_bit_size(mod, inst.type_id), false));
        return true;
    }
    if (cname.starts_with("air.get_num_samples.")) {
        const bool narrow = cname == "air.get_num_samples.i16" || cname == "air.get_num_samples.u16";
        const bool wide = cname == "air.get_num_samples.i32" || cname == "air.get_num_samples.u32";
        const unsigned bits = narrow ? 16 : 32;
        // The framebuffer query carries a reserved i32 zero, unlike the texture-handle query.
        const auto *control = inst.operands.size() == 2 ? get_value(mod, &fn, inst.operands[1]) : nullptr;
        auto integer = [&](uint32_t type, unsigned width) {
            return type < mod.types.size() &&
                   mod.types[type].kind == TypeKind::Integer &&
                   mod.types[type].bit_width == width;
        };
        if (ep.stage != NVAIR_STAGE_FRAGMENT ||
            (!narrow && !wide) ||
            !integer(inst.type_id, bits) ||
            !control ||
            !integer(control->type_id, 32) ||
            (control->kind != ValueKind::ConstNull && (control->kind != ValueKind::ConstInt || control->int_val))) {
            err = "Invalid framebuffer sample count query: " + cname;
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            return true;
        }
        nir_def *samples =
            emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_SAMPLE_COUNT_OFFSET), 4);
        bind_val(inst.result_val, coerce_bits(&b, samples, bits, false));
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
        sp = convert_float_width(sp, dst_bits);
        bind_val(inst.result_val, resize_vec(&b, sp, value_num_components(mod, inst.type_id)));
        return true;
    }
    if (cname.starts_with("air.interpolate_")) {
        uint32_t input = inst.operands.size() >= 2 ? inst.operands[1] : kInvalidId;
        const auto def = def_inst_map.find(input);
        if (!stage_in_vars.count(input) &&
            def != def_inst_map.end() &&
            def->second->op == InstOp::Load &&
            !def->second->operands.empty())
            input = def->second->operands.front();
        const auto it = stage_in_vars.find(input);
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
        bind_val(inst.result_val, convert_float_width(&ld->def, dst_bits));
        return true;
    }

    auto emit_mesh_store =
        [&](bool is_per_prim, int slot, uint32_t component, nir_def *vtx_or_prim, nir_def *val, nir_alu_type src_type) {
            nir_def *sv = val;
            const unsigned bits = nir_alu_type_get_type_size(src_type);
            if (sv->bit_size < bits)
                sv = src_type == nir_type_float32 ? convert_float_width(sv, bits)
                                                  : coerce_bits(&b, sv, bits, src_type == nir_type_int32);
            else if (sv->bit_size > bits)
                sv = nir_bitcast_vector(&b, sv, bits);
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
        // Check each child grid before NAK multiplies its dimensions in 32 bits.
        auto *limit = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_MESH_GRID_LIMIT_OFFSET), 4);
        auto *x = nir_channel(&b, g, 0);
        auto *y = nir_channel(&b, g, 1);
        auto *z = nir_channel(&b, g, 2);
        auto *axes = nir_ult_imm(&b, nir_ior(&b, y, z), UINT16_MAX + 1u);
        auto *count = nir_umul_2x32_64(&b, x, nir_imul(&b, y, z));
        auto *valid = nir_iand(&b, axes, nir_uge(&b, nir_u2u64(&b, limit), count));
        g = nir_bcsel(&b, valid, g, nir_imm_zero(&b, 3, 32));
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
    const bool primitive_data = cname.starts_with("air.set_primitive_data_mesh");
    if ((primitive_data || cname.starts_with("air.set_vertex_data_mesh")) && inst.operands.size() >= 5) {
        const AirValue *av_idx = get_value(mod, &fn, inst.operands[2]);
        const uint32_t aidx =
            (av_idx && av_idx->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(av_idx->int_val) : 0u;
        const AirOutDesc *output = nullptr;
        for (const auto &od : primitive_data ? ep.mesh_prim_outs : ep.mesh_vertex_outs) {
            if (od.semantic == OutSemantic::UserOutput && od.index == aidx) {
                output = &od;
                break;
            }
        }
        const AirValue *val = get_value(mod, &fn, inst.operands[4]);
        if (!val || val->type_id >= mod.types.size()) {
            err = "missing mesh output type";
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            return true;
        }
        const auto *storage = stage_io_storage(air_type_to_glsl(mod, val->type_id), output);
        const auto type = glsl_type_is_64bit(storage) ? nir_type_uint32 : nir_get_nir_type_for_glsl_type(storage);
        emit_mesh_store(primitive_data,
                        VARYING_SLOT_VAR0 + static_cast<int>(output ? output->user_loc : aidx),
                        0,
                        arg(2),
                        arg(3),
                        type);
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
