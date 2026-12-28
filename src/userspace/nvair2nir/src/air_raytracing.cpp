//
// air_raytracing.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

#include <algorithm>
#include <ar.h>
#include <charconv>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace nvair {

using RuntimeMembers = std::unordered_map<std::string_view, std::string_view>;

static bool read_archive(std::string_view bytes, RuntimeMembers &members) {
    if (!bytes.starts_with(ARMAG))
        return false;
    bytes.remove_prefix(SARMAG);
    auto decimal = [](std::string_view field, size_t &value) {
        const size_t padding = field.find(' ');
        if (padding != field.npos && field.find_first_not_of(' ', padding) != field.npos)
            return false;
        field = field.substr(0, padding);
        const auto end = field.data() + field.size();
        const auto parsed = std::from_chars(field.data(), end, value);
        return parsed.ec == std::errc {} && parsed.ptr == end;
    };
    while (!bytes.empty()) {
        ar_hdr header;
        if (bytes.size() < sizeof(header))
            return false;
        std::memcpy(&header, bytes.data(), sizeof(header));
        bytes.remove_prefix(sizeof(header));
        std::string_view name(header.ar_name, sizeof(header.ar_name));
        size_t size, length;
        if (std::memcmp(header.ar_fmag, ARFMAG, sizeof(header.ar_fmag)) ||
            !decimal({header.ar_size, sizeof(header.ar_size)}, size) ||
            size > bytes.size() ||
            (size % 2 && size == bytes.size()) ||
            !name.starts_with(AR_EFMT1) ||
            !decimal(name.substr(sizeof(AR_EFMT1) - 1), length) ||
            length >= size)
            return false;
        name = bytes.substr(0, length);
        const auto padding = name.find('\0');
        if (padding != name.npos && name.find_first_not_of('\0', padding) != name.npos)
            return false;
        name = name.substr(0, padding);
        if (name.empty() || !members.emplace(name, bytes.substr(length, size - length)).second)
            return false;
        bytes.remove_prefix(size + size % 2);
    }
    return !members.empty();
}

static bool query_size(const RuntimeMembers &members, const std::string &name, uint32_t &size, std::string &err) {
    auto member = members.find(name);
    if (member == members.end())
        return false;
    AirModule mod;
    auto bytes = member->second;
    if (parse_llvm_bitcode(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), mod, err) != NVAIR_OK)
        return false;
    for (const auto &global : mod.values) {
        if (global.kind != ValueKind::GlobalVar ||
            global.name != name ||
            !global.is_constant_global ||
            global.global_init_val >= mod.values.size())
            continue;
        const auto &value = mod.values[global.global_init_val];
        if (value.kind != ValueKind::ConstInt ||
            !value.int_val ||
            value.int_val > UINT32_MAX ||
            value.type_id >= mod.types.size() ||
            mod.types[value.type_id].kind != TypeKind::Integer ||
            mod.types[value.type_id].bit_width != 32)
            return false;
        size = static_cast<uint32_t>(value.int_val);
        return true;
    }
    return false;
}

bool is_raytracing_intrinsic(std::string_view name) {
    if (!name.starts_with("air."))
        return false;
    name.remove_prefix(sizeof("air.") - 1);
    const auto split = name.find('.');
    const auto operation = name.substr(0, split);
    if (operation != "intersect" && !operation.ends_with("_intersection_query"))
        return false;
    const auto tags = name.substr(operation.size());
    if (operation == "intersect" &&
        (tags == ".instancing.world_space_data" || tags == ".instancing.triangle_data.world_space_data"))
        return true;
    return tags.empty() || tags == ".triangle_data" || tags == ".instancing" || tags == ".instancing.triangle_data";
}

void AirToNirConverter::allocate_intersection_query(const AirInst &inst, InlineTarget init) {
    const auto &runtime = *init.module;
    const auto &fn = *init.function;
    if (inst.operands.size() != 1 ||
        inst.result_val == kInvalidId ||
        !is_pointer_type(mod, inst.type_id) ||
        mod.types[inst.type_id].addrspace != kAddrSpacePrivate ||
        fn.func_type_id >= runtime.types.size() ||
        runtime.types[fn.func_type_id].ret_type >= runtime.types.size() ||
        runtime.types[runtime.types[fn.func_type_id].ret_type].kind != TypeKind::Void ||
        fn.arg_vals.size() != 2 ||
        !std::all_of(fn.arg_vals.begin(), fn.arg_vals.end(), [&](uint32_t id) {
            const auto *v = get_value(runtime, &fn, id);
            return v &&
                   is_pointer_type(runtime, v->type_id) &&
                   runtime.types[v->type_id].addrspace == kAddrSpacePrivate;
        })) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Incompatible intersection query initializer";
        return;
    }
    // The runtime owns the query layout and connects its private traversal stack.
    const auto data = alloc_scratch(runtime.query_data_size, 1, sizeof(float[4]));
    const auto stack = alloc_scratch(runtime.query_stack_size);
    if (data == kInvalidId || stack == kInvalidId)
        return;
    std::vector<nir_def *> args {nir_imm_int(&b, data), nir_imm_int(&b, stack)};
    bind_val(inst.result_val, args.front());
    inline_resolved_callee(AirInst {}, runtime, fn, init.options, nullptr, nullptr, &args);
}

static bool validate_intersection_callback(const LinkedAirUnit &unit) {
    if (!unit.callback || unit.function_index >= unit.mod.functions.size())
        return false;
    const auto &entry = unit.callback->entry;
    const auto &mod = unit.mod;
    const auto &fn = mod.functions[unit.function_index];
    if (entry.func_index != unit.function_index ||
        (entry.intersection != IntersectionKind::Triangle && entry.intersection != IntersectionKind::BoundingBox) ||
        entry.args.size() != fn.arg_vals.size() ||
        fn.func_type_id >= mod.types.size() ||
        fn.is_declaration ||
        fn.blocks.empty())
        return false;
    const auto &signature = mod.types[fn.func_type_id];
    if (signature.kind != TypeKind::Function || signature.is_vararg || signature.fields.size() != entry.args.size())
        return false;
    for (size_t k = 0; k < entry.args.size(); ++k) {
        const auto *param = get_value(mod, &fn, fn.arg_vals[k]);
        if (entry.args[k].arg_index != k ||
            !param ||
            param->kind != ValueKind::Argument ||
            param->type_id >= mod.types.size() ||
            signature.fields[k] != param->type_id)
            return false;
    }
    const auto result = signature.ret_type;
    if (result >= mod.types.size())
        return false;
    const auto &type = mod.types[result];
    const bool aggregate = type.kind == TypeKind::Struct;
    if (entry.outputs.size() != (aggregate ? type.fields.size() : 1))
        return false;
    std::unordered_set<OutSemantic> fields;
    for (size_t i = 0; i < entry.outputs.size(); ++i) {
        auto semantic = entry.outputs[i].semantic;
        auto field = aggregate ? type.fields[i] : result;
        if (field >= mod.types.size() || (!entry.outputs[i].disabled && !fields.insert(semantic).second))
            return false;
        const auto &t = mod.types[field];
        if (semantic == OutSemantic::Distance) {
            if (t.kind != TypeKind::Float)
                return false;
        } else if ((semantic != OutSemantic::AcceptIntersection && semantic != OutSemantic::ContinueSearch) ||
                   t.kind != TypeKind::Integer ||
                   t.bit_width != 1)
            return false;
    }
    return fields.contains(OutSemantic::AcceptIntersection) &&
           fields.contains(OutSemantic::Distance) == (entry.intersection == IntersectionKind::BoundingBox);
}

// Keep the projected call stable for both pointer provenance and inlining.
static bool project_intersection(const AirModule &runtime,
                                 const AirFunction &fn,
                                 const AirInst &inst,
                                 std::vector<LinkedAirUnit> &units) {
    using S = ArgSemantic;
    if ((fn.name != "air.intersect" && !fn.name.starts_with("air.intersect.")) ||
        inst.result_val == kInvalidId ||
        inst.type_id >= runtime.types.size())
        return false;
    const bool instancing = fn.name.find(".instancing") != std::string::npos;
    const bool triangle_data = fn.name.find(".triangle_data") != std::string::npos;
    const bool world_space = fn.name.ends_with(".world_space_data");
    const auto &result = runtime.types[inst.type_id];
    const bool box = result.kind == TypeKind::Struct;
    if (box && (result.fields.size() != 2 ||
                result.fields[0] >= runtime.types.size() ||
                result.fields[1] >= runtime.types.size() ||
                runtime.types[result.fields[1]].kind != TypeKind::Float))
        return false;
    const auto &flags = box ? runtime.types[result.fields[0]] : result;
    if (flags.kind != TypeKind::Integer || flags.bit_width != 32)
        return false;
    std::vector<S> inputs {S::RayOrigin,
                           S::RayDirection,
                           S::MinDistance,
                           S::MaxDistance,
                           S::Unknown,
                           S::ObjectPayload,
                           S::GeometryId,
                           S::GeometryTableOffset,
                           S::PrimitiveData,
                           S::PrimitiveId,
                           box ? S::OpaquePrimitive : S::Distance};
    if (instancing)
        inputs.insert(inputs.end(), {S::InstanceId, S::UserInstanceId, S::InstanceTableOffset});
    constexpr S world_inputs[] {S::WorldSpaceOrigin, S::WorldSpaceDirection, S::WorldToObjectTransform};
    // The runtime also contains a scalar curve call without triangle attributes.
    if (!box && triangle_data) {
        if (inst.operands.size() == 1 + inputs.size() + (world_space ? std::size(world_inputs) : 0))
            return true;
        inputs.insert(inputs.end(), {S::BarycentricCoord, S::FrontFacing});
    }
    if (world_space)
        inputs.insert(inputs.end(), std::begin(world_inputs), std::end(world_inputs));
    if (inst.operands.size() != 1 + inputs.size())
        return false;
    auto *table = get_value(runtime, &fn, inst.operands[1 + IntersectionCallback::table_argument]);
    if (!table ||
        !is_pointer_type(runtime, table->type_id) ||
        runtime.types[table->type_id].addrspace != kAddrSpaceDevice)
        return false;
    for (auto &unit : units) {
        if (!unit.callback)
            continue;
        const auto &entry = unit.callback->entry;
        if (entry.instancing != instancing ||
            entry.triangle_data != triangle_data ||
            entry.world_space_data != world_space ||
            box != (entry.intersection == IntersectionKind::BoundingBox))
            continue;
        const auto &callee = unit.mod.functions[unit.function_index];
        auto &call = unit.callback->calls[&inst];
        call.op = InstOp::Call;
        call.type_id = inst.type_id;
        call.result_val = inst.result_val;
        call.operands.push_back(inst.operands.front());
        for (const auto &arg : entry.args) {
            if (arg.arg_index != call.operands.size() - 1 || arg.semantic == S::Unknown)
                return false;
            auto *param = get_value(unit.mod, &callee, callee.arg_vals[arg.arg_index]);
            if (!param || param->type_id >= unit.mod.types.size())
                return false;
            if (arg.semantic == S::Buffer || arg.semantic == S::ResourceHandle) {
                if ((!arg.disabled && (!arg.has_location || arg.location_index >= NV_ROOT_CBUF_MAX_BUFFERS)) ||
                    arg.array_size != 1 ||
                    !is_pointer_type(unit.mod, param->type_id) ||
                    (unit.mod.types[param->type_id].addrspace != kAddrSpaceDevice &&
                     unit.mod.types[param->type_id].addrspace != kAddrSpaceConstant))
                    return false;
                call.operands.push_back(kInvalidId);
                continue;
            }
            auto source = arg.semantic == S::ObjectToWorldTransform ? S::WorldToObjectTransform : arg.semantic;
            auto found = std::find(inputs.begin(), inputs.end(), source);
            if (found == inputs.end())
                return false;
            auto id = inst.operands[1 + (found - inputs.begin())];
            auto *v = get_value(runtime, &fn, id);
            if (!v || v->type_id >= runtime.types.size())
                return false;
            const auto &from = runtime.types[v->type_id];
            const auto &to = unit.mod.types[param->type_id];
            const bool narrow = from.kind == TypeKind::Integer &&
                                from.bit_width == 32 &&
                                to.kind == TypeKind::Integer &&
                                to.bit_width == 16;
            if (!narrow && !AirToNirConverter::air_type_shape_compatible(runtime, v->type_id, unit.mod, param->type_id))
                return false;
            call.operands.push_back(arg.disabled ? kInvalidId : id);
        }
    }
    return true;
}

void AirToNirConverter::inline_intersection(const IndirectCand &candidate,
                                            nir_def *table,
                                            nir_variable *flags,
                                            nir_variable *distance,
                                            std::vector<nir_def *> args) {
    const auto &entry = *candidate.callback;
    const auto &lib = *candidate.cmod;
    args.resize(entry.args.size());
    for (const auto &arg : entry.args) {
        if (args[arg.arg_index])
            continue;
        auto *param = get_value(lib, candidate.cfn, candidate.cfn->arg_vals[arg.arg_index]);
        if (arg.disabled) {
            args[arg.arg_index] =
                unavailable_input(value_num_components(lib, param->type_id), scalar_bit_size(lib, param->type_id));
            continue;
        }
        auto source = candidate.call->operands[1 + arg.arg_index];
        if (source != kInvalidId) {
            const auto &type = lib.types[param->type_id];
            if (type.kind == TypeKind::Integer && type.bit_width == 16)
                args[arg.arg_index] = nir_u2u16(&b, get_val(source));
            // The inverse comes first. Each float4x3 has four SIMD-aligned float3 columns.
            if (arg.semantic == ArgSemantic::ObjectToWorldTransform)
                args[arg.arg_index] = nir_iadd_imm(&b, get_val(source), sizeof(float[4][4]));
            continue;
        }
        // Bound resource addresses immediately precede the function slots.
        const int64_t offset = (int64_t(arg.location_index) - NV_ROOT_CBUF_MAX_BUFFERS) * int64_t(sizeof(uint64_t));
        args[arg.arg_index] = emit_load_global(&b, 1, 64, nir_iadd_imm(&b, table, offset), 8, true);
    }
    const auto result = lib.types[candidate.cfn->func_type_id].ret_type;
    const auto &type = lib.types[result];
    const bool aggregate = type.kind == TypeKind::Struct;
    std::vector<nir_variable *> outputs;
    for (size_t i = 0; i < entry.outputs.size(); ++i) {
        auto ty = aggregate ? type.fields[i] : result;
        outputs.push_back(nir_local_variable_create(b.impl, air_type_to_glsl(lib, ty), "ift_result"));
    }
    inline_resolved_callee(*candidate.call,
                           lib,
                           *candidate.cfn,
                           candidate.copts,
                           aggregate ? nullptr : outputs.front(),
                           aggregate ? &outputs : nullptr,
                           &args);
    if (fatal_status != NVAIR_OK)
        return;
    nir_def *accept = nullptr;
    nir_def *resume = nir_imm_int(&b, 1);
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (entry.outputs[i].disabled)
            continue;
        auto *value = nir_load_var(&b, outputs[i]);
        if (entry.outputs[i].semantic == OutSemantic::Distance)
            store_var_typed(&b, distance, value);
        else if (entry.outputs[i].semantic == OutSemantic::AcceptIntersection)
            accept = nir_b2i32(&b, value);
        else
            resume = nir_b2i32(&b, value);
    }
    store_var_typed(&b, flags, nir_ior(&b, accept, nir_ishl_imm(&b, resume, 1)));
}

NVAirStatus link_raytracing_runtime(const NVAirCompileOptions &opts,
                                    const AirModule &mod,
                                    std::vector<LinkedAirUnit> &units,
                                    std::string &err) {
    RuntimeMembers members;
    if (!read_archive({static_cast<const char *>(opts.raytracing_runtime), opts.raytracing_runtime_size}, members)) {
        err = "Invalid ray tracing runtime archive";
        return NVAIR_ERR_PARSE_BITCODE;
    }
    std::vector<std::pair<std::string, std::string>> imports;
    std::unordered_set<std::string> seen;
    auto collect = [&](const AirModule &source) {
        for (const auto &fn : source.functions) {
            if (!fn.is_declaration)
                continue;
            if (source.is_raytracing_runtime) {
                if (fn.name.starts_with("__loweringlib.internal.") && seen.insert(fn.name).second)
                    imports.emplace_back(fn.name, fn.name);
            } else if (is_raytracing_intrinsic(fn.name) &&
                       !fn.name.starts_with("air.deallocate_intersection_query") &&
                       seen.insert(fn.name).second) {
                auto operation = fn.name.substr(sizeof("air.") - 1);
                if (operation.starts_with("allocate_intersection_query"))
                    operation.replace(0, sizeof("allocate_intersection_query") - 1, "intersection_query_data_init");
                std::string symbol = "__air_raytracing_impl_" + operation;
                std::replace(symbol.begin(), symbol.end(), '.', '_');
                imports.emplace_back(std::move(symbol), fn.name);
            }
        }
    };
    collect(mod);
    for (const auto &unit : units)
        collect(unit.mod);
    for (size_t i = 0; i < imports.size(); ++i) {
        const auto &[symbol, name] = imports[i];
        auto member = members.find(symbol);
        if (member == members.end()) {
            err = "Missing ray tracing runtime member: " + symbol;
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
        const auto bc = member->second;
        auto &unit = units.emplace_back();
        auto &lib = unit.mod;
        auto status = parse_llvm_bitcode(reinterpret_cast<const uint8_t *>(bc.data()), bc.size(), lib, err);
        if (status != NVAIR_OK)
            return status;
        const auto index = lib.find_function(symbol);
        if (index >= lib.functions.size() ||
            lib.functions[index].is_declaration ||
            lib.functions[index].blocks.empty()) {
            err = "Invalid ray tracing runtime definition: " + symbol;
            return NVAIR_ERR_PARSE_BITCODE;
        }
        unit.function_index = index;
        if (name.starts_with("air.allocate_intersection_query")) {
            auto suffix = symbol.substr(sizeof("__air_raytracing_impl_intersection_query_data_init") - 1);
            if (!query_size(members,
                            "__air_raytracing_impl_intersection_query_data_alloc_size" + suffix,
                            lib.query_data_size,
                            err) ||
                !query_size(members,
                            "__air_raytracing_impl_intersection_query_stack_alloc_size" + suffix,
                            lib.query_stack_size,
                            err)) {
                err = "Invalid intersection query allocation sizes: " + name;
                return NVAIR_ERR_PARSE_BITCODE;
            }
        }
        lib.is_raytracing_runtime = true;
        lib.functions[index].name = name;
        collect(lib);
    }
    std::unordered_set<uint64_t> ids;
    for (const auto &unit : units) {
        if (unit.callback && (!ids.insert(unit.function_id).second || !validate_intersection_callback(unit))) {
            err = "Invalid intersection callback definition";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
    }
    for (const auto &unit : units) {
        if (!unit.mod.is_raytracing_runtime)
            continue;
        const auto &fn = unit.mod.functions[unit.function_index];
        for (const auto &inst : fn.insts) {
            if (inst.op != InstOp::Call || inst.operands.empty())
                continue;
            auto *target = get_value(unit.mod, &fn, inst.operands.front());
            if (target && target->kind == ValueKind::Function)
                continue;
            if (!project_intersection(unit.mod, fn, inst, units)) {
                err = "Incompatible intersection callback in " + fn.name;
                return NVAIR_ERR_UNSUPPORTED_IR;
            }
        }
    }
    return NVAIR_OK;
}

}

bool nvair_supports_raytracing_runtime(const void *data, size_t size) {
    nvair::RuntimeMembers members;
    if (!data || !nvair::read_archive({static_cast<const char *>(data), size}, members))
        return false;
    for (auto suffix : {"", "_triangle_data", "_instancing", "_instancing_triangle_data"}) {
        for (auto operation : {"intersect",
                               "intersection_query_data_alloc_size",
                               "intersection_query_stack_alloc_size",
                               "intersection_query_data_init",
                               "reset_intersection_query",
                               "next_intersection_query",
                               "abort_intersection_query",
                               "commit_triangle_intersection_intersection_query",
                               "commit_bounding_box_intersection_intersection_query"}) {
            if (!members.contains(std::string("__air_raytracing_impl_") + operation + suffix))
                return false;
        }
    }
    return members.contains("__air_raytracing_impl_intersect_instancing_world_space_data") &&
           members.contains("__air_raytracing_impl_intersect_instancing_triangle_data_world_space_data");
}
