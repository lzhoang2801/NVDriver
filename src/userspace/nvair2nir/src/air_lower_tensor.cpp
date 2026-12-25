//
// air_lower_tensor.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

namespace nvair {

namespace {

enum class TensorOp : uint8_t {
    None,
    DescriptorSize,
    Null,
    IsNull,
    Init,
    Slice,
    DataPointer,
    Extent,
    Stride,
    Load,
    Store,
};

TensorOp tensor_op(std::string_view name) {
    constexpr std::string_view kPrefix = "air.";
    if (!name.starts_with(kPrefix) || name.find("_tensor") == std::string_view::npos)
        return TensorOp::None;
    name.remove_prefix(kPrefix.size());
    static constexpr std::pair<std::string_view, TensorOp> kOps[] = {
        {"get_descriptor_size_tensor", TensorOp::DescriptorSize},
        {"get_null_", TensorOp::Null},
        {"is_null_", TensorOp::IsNull},
        {"init_strided_", TensorOp::Init},
        {"slice_", TensorOp::Slice},
        {"get_data_pointer_", TensorOp::DataPointer},
        {"get_extent_", TensorOp::Extent},
        {"get_stride_", TensorOp::Stride},
        {"load_", TensorOp::Load},
        {"store_", TensorOp::Store},
    };
    for (const auto &[prefix, op] : kOps)
        if (name.starts_with(prefix))
            return op;
    return TensorOp::None;
}

// The element codes that the Metal compiler passes to the tensor functions.
unsigned tensor_element_bits(uint64_t code) {
    static constexpr uint8_t kBits[] = {32, 16, 16, 8, 8, 16, 16, 32, 32};
    return code < std::size(kBits) ? kBits[code] : 0u;
}

unsigned index_bits(std::string_view name) {
    if (name.find(".i16") != std::string_view::npos)
        return 16u;
    return name.find(".i64") != std::string_view::npos ? 64u : 32u;
}

} // namespace

bool is_tensor_call(const std::string &name) {
    return tensor_op(name) != TensorOp::None;
}

uint32_t tensor_pointer_space(std::string_view name) {
    switch (tensor_op(name)) {
    case TensorOp::Null:
        return kAddrSpaceDevice;
    case TensorOp::DataPointer:
    case TensorOp::Load:
    case TensorOp::Store:
        return name.find(".private") != std::string_view::npos    ? kAddrSpacePrivate
               : name.find(".local") != std::string_view::npos    ? kAddrSpaceThreadgroup
               : name.find(".constant") != std::string_view::npos ? kAddrSpaceConstant
                                                                  : kAddrSpaceDevice;
    default:
        return kAddrSpaceGeneric;
    }
}

bool is_tensor_index_operand(const std::string &name, size_t operand) {
    switch (tensor_op(name)) {
    case TensorOp::Init:
    case TensorOp::Slice:
        return operand == 4u || operand == 5u;
    case TensorOp::DataPointer:
        return operand == 3u;
    case TensorOp::Load:
    case TensorOp::Store:
        return operand == 3u || operand == 4u;
    default:
        return false;
    }
}

// The compiler sizes an inline tensor with a call, which it can place behind a helper function.
std::optional<uint64_t> AirToNirConverter::constant_size(const AirFunction &function, uint32_t vid, int depth) const {
    if (depth > 32)
        return std::nullopt;
    const AirValue *value = get_value(mod, &function, vid);
    if (value && value->kind == ValueKind::ConstInt)
        return value->int_val;
    if (value && value->kind == ValueKind::ConstNull)
        return 0u;
    for (const auto &inst : function.insts) {
        if (inst.result_val != vid || inst.operands.empty())
            continue;
        if (inst.op == InstOp::Cast || inst.op == InstOp::Freeze)
            return constant_size(function, inst.operands[0], depth + 1);
        if (inst.op != InstOp::Call)
            return std::nullopt;
        const AirValue *callee = get_value(mod, &function, inst.operands[0]);
        if (!callee || callee->kind != ValueKind::Function || callee->func_index >= mod.functions.size())
            return std::nullopt;
        if (tensor_op(callee->name) == TensorOp::DescriptorSize)
            return NV_TENSOR_MAX_BYTES;
        const AirFunction &body = mod.functions[callee->func_index];
        std::optional<uint64_t> size;
        for (const auto &ret : body.insts) {
            if (ret.op != InstOp::Ret || ret.operands.empty())
                continue;
            const auto returned = constant_size(body, ret.operands[0], depth + 1);
            if (!returned || (size && *size != *returned))
                return std::nullopt;
            size = returned;
        }
        return size;
    }
    return std::nullopt;
}

bool AirToNirConverter::read_tensor_indices(
    uint32_t vid, unsigned rank, unsigned bits, bool is_signed, std::vector<nir_def *> &out) {
    out.clear();
    const AirValue *value = get_value(mod, &fn, vid);
    if (!value || value->kind == ValueKind::ConstNull || value->kind == ValueKind::ConstUndef || rank == 0u)
        return false;
    auto widen = [&](nir_def *v) {
        v = nir_channel(&b, v, 0);
        return v->bit_size == 64u ? v : is_signed ? nir_i2i64(&b, v) : nir_u2u64(&b, v);
    };
    auto path = alloca_paths.find(vid);
    if (path != alloca_paths.end()) {
        AllocaPath array = path->second;
        uint32_t first = 0u;
        if (!array.is_counted_array && !array.steps.empty() && array.steps.back().kind == AllocaStep::ArrayConst) {
            first = array.steps.back().idx;
            array.steps.pop_back();
        }
        if (nir_deref_instr *deref = materialize_alloca_deref(array)) {
            // A one-element array collapses to its element.
            const bool indexed = glsl_type_is_array_or_matrix(deref->type) || glsl_type_is_vector(deref->type);
            for (unsigned i = 0u; i < rank; ++i)
                out.push_back(widen(nir_load_deref(
                    &b, indexed ? nir_build_deref_array_imm(&b, deref, static_cast<int64_t>(first) + i) : deref)));
            return true;
        }
    }
    const uint32_t bytes = bits / 8u;
    if (get_ptr_space(vid) != kAddrSpacePrivate) {
        nir_def *base = coerce_bits(&b, get_val(vid), 64, false);
        for (unsigned i = 0u; i < rank; ++i)
            out.push_back(widen(emit_load_global(&b, 1, bits, nir_iadd_imm(&b, base, i * bytes), bytes, false)));
        return true;
    }
    mark_scratch_untracked();
    nir_def *base = coerce_bits(&b, get_val(vid), 32, false);
    for (unsigned i = 0u; i < rank; ++i)
        out.push_back(widen(emit_load_scratch(&b, 1, bits, nir_iadd_imm(&b, base, i * bytes), bytes)));
    return true;
}

// A tensor is a pointer to a descriptor. Handles point to one that the driver keeps in device memory, while an inline
// tensor is itself a descriptor in private memory.
bool AirToNirConverter::lower_tensor_call(const AirInst &inst, const std::string &name) {
    const TensorOp op = tensor_op(name);
    if (op == TensorOp::None)
        return false;
    const std::string_view full(name);
    auto fail = [&](const char *reason) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = std::string(reason) + ": " + name;
        return true;
    };
    auto operand = [&](size_t i) { return inst.operands[1u + i]; };
    const size_t count = inst.operands.empty() ? 0u : inst.operands.size() - 1u;
    auto constant = [&](size_t i, uint64_t &out) {
        const AirValue *v = i < count ? get_value(mod, &fn, operand(i)) : nullptr;
        if (!v || (v->kind != ValueKind::ConstInt && v->kind != ValueKind::ConstNull))
            return false;
        out = v->kind == ValueKind::ConstInt ? v->int_val : 0u;
        return true;
    };

    if (op == TensorOp::DescriptorSize) {
        bind_val(inst.result_val, nir_imm_intN_t(&b, NV_TENSOR_MAX_BYTES, scalar_bit_size(mod, inst.type_id)));
        return true;
    }
    if (op == TensorOp::Null) {
        bind_val(inst.result_val, nir_imm_int64(&b, 0));
        ptr_addrspace[inst.result_val] = kAddrSpaceDevice;
        return true;
    }
    if (count == 0u)
        return fail("Malformed tensor call");

    // The first memory space in the name is the descriptor's, except that a slice also names its source.
    auto is_private = [&](size_t i) { return get_ptr_space(operand(i)) == kAddrSpacePrivate; };
    struct Descriptor {
        nir_def *base;
        bool scratch;
    };
    auto descriptor = [&](size_t i) {
        const bool scratch = is_private(i);
        if (scratch)
            mark_scratch_untracked();
        return Descriptor {coerce_bits(&b, get_val(operand(i)), scratch ? 32u : 64u, false), scratch};
    };
    auto load_field = [&](const Descriptor &d, nir_def *offset, unsigned bits) {
        const uint32_t align = bits / 8u;
        return d.scratch ? emit_load_scratch(&b, 1, bits, nir_iadd(&b, d.base, offset), align)
                         : emit_load_global(&b, 1, bits, nir_iadd(&b, d.base, nir_u2u64(&b, offset)), align, true);
    };
    auto dimension = [&](nir_def *index, uint32_t field) {
        return nir_iadd_imm(
            &b, nir_imul_imm(&b, coerce_bits(&b, index, 32, false), NV_TENSOR_DIM_BYTES), NV_TENSOR_DIMS_OFFSET + field);
    };
    auto dimension_imm = [&](unsigned index, uint32_t field) {
        return nir_imm_int(&b, static_cast<int>(NV_TENSOR_DIMS_OFFSET + index * NV_TENSOR_DIM_BYTES + field));
    };
    auto data_field = [&] { return nir_imm_int(&b, NV_TENSOR_DATA_OFFSET); };
    auto bits_field = [&] { return nir_imm_int(&b, NV_TENSOR_BITS_OFFSET); };

    if (op == TensorOp::IsNull) {
        const Descriptor d = descriptor(0);
        nir_def *value = d.scratch ? load_field(d, data_field(), 64) : d.base;
        bind_val(inst.result_val, nir_ieq_imm(&b, value, 0));
        return true;
    }
    if (op == TensorOp::Extent || op == TensorOp::Stride) {
        if (count < 3u)
            return fail("Malformed tensor call");
        const Descriptor d = descriptor(0);
        nir_def *value = load_field(
            d, dimension(get_val(operand(2)), op == TensorOp::Extent ? NV_TENSOR_DIM_EXTENT : NV_TENSOR_DIM_STRIDE), 64);
        bind_val(inst.result_val, coerce_bits(&b, value, scalar_bit_size(mod, inst.type_id), false));
        return true;
    }

    uint64_t rank = 0u;
    if (!constant(op == TensorOp::Slice ? 2u : 1u, rank) || rank > NV_TENSOR_MAX_RANK)
        return fail("Unresolved tensor rank");
    const unsigned width = index_bits(full);
    const bool is_signed = full.find(".u.") == std::string_view::npos;

    auto store_field = [&](const Descriptor &d, nir_def *offset, nir_def *value) {
        emit_store_scratch(&b, value, nir_iadd(&b, d.base, offset), value->bit_size / 8u);
    };
    // Element distance of a set of indices from the start of the tensor.
    auto distance = [&](const Descriptor &d, const std::vector<nir_def *> &indices) {
        nir_def *sum = nir_imm_int64(&b, 0);
        for (unsigned i = 0u; i < indices.size(); ++i)
            sum = nir_iadd(
                &b, sum, nir_imul(&b, indices[i], load_field(d, dimension_imm(i, NV_TENSOR_DIM_STRIDE), 64)));
        return sum;
    };
    auto to_bytes = [&](nir_def *elements, nir_def *bits) {
        return nir_ishr_imm(&b, nir_imul(&b, elements, nir_u2u64(&b, bits)), 3);
    };

    if (op == TensorOp::Init) {
        if (count < 6u || !is_private(0))
            return fail("Malformed tensor call");
        const Descriptor d = descriptor(0);
        const AirValue *pointer = get_value(mod, &fn, operand(2));
        const uint32_t space = get_ptr_space(operand(2));
        uint64_t code = 0u;
        const unsigned bits = constant(5, code) ? tensor_element_bits(code) : 0u;
        nir_def *data = nir_imm_int64(&b, 0);
        if (pointer && pointer->kind != ValueKind::ConstNull && pointer->kind != ValueKind::ConstUndef) {
            if (!bits)
                return fail("Unsupported tensor element");
            data = coerce_bits(&b, get_val(operand(2)), is_32bit_addrspace(space) ? 32u : 64u, false);
            // Offset zero is a valid address in the 32-bit spaces, but only a null tensor has a null pointer.
            if (is_32bit_addrspace(space))
                data = nir_ior_imm(&b, nir_u2u64(&b, data), 1ull << 32);
            if (space == kAddrSpacePrivate)
                mark_scratch_untracked();
        }
        std::vector<nir_def *> extents;
        std::vector<nir_def *> strides;
        if (rank && (!read_tensor_indices(operand(3), rank, width, true, extents) ||
                     !read_tensor_indices(operand(4), rank, width, true, strides)))
            return fail("Unresolved tensor layout");
        store_field(d, data_field(), data);
        store_field(d, bits_field(), nir_imm_int(&b, static_cast<int>(bits)));
        for (unsigned i = 0u; i < rank; ++i) {
            store_field(d, dimension_imm(i, NV_TENSOR_DIM_EXTENT), extents[i]);
            store_field(d, dimension_imm(i, NV_TENSOR_DIM_STRIDE), strides[i]);
        }
        return true;
    }
    if (op == TensorOp::Slice) {
        if (count < 5u || !is_private(0))
            return fail("Malformed tensor call");
        const Descriptor d = descriptor(0);
        const Descriptor source = descriptor(1);
        std::vector<nir_def *> offsets;
        std::vector<nir_def *> extents;
        const bool moved = read_tensor_indices(operand(3), rank, width, is_signed, offsets);
        const bool resized = read_tensor_indices(operand(4), rank, width, is_signed, extents);
        nir_def *data = load_field(source, data_field(), 64);
        nir_def *bits = load_field(source, bits_field(), 32);
        if (moved)
            data = nir_iadd(&b, data, to_bytes(distance(source, offsets), bits));
        // Source and destination may be the same descriptor, so read every field first.
        std::vector<nir_def *> strides;
        for (unsigned i = 0u; i < rank; ++i) {
            strides.push_back(load_field(source, dimension_imm(i, NV_TENSOR_DIM_STRIDE), 64));
            if (!resized) {
                nir_def *extent = load_field(source, dimension_imm(i, NV_TENSOR_DIM_EXTENT), 64);
                extents.push_back(moved ? nir_isub(&b, extent, offsets[i]) : extent);
            }
        }
        store_field(d, data_field(), data);
        store_field(d, bits_field(), bits);
        for (unsigned i = 0u; i < rank; ++i) {
            store_field(d, dimension_imm(i, NV_TENSOR_DIM_EXTENT), extents[i]);
            store_field(d, dimension_imm(i, NV_TENSOR_DIM_STRIDE), strides[i]);
        }
        return true;
    }

    const bool load = op == TensorOp::Load;
    const bool store = op == TensorOp::Store;
    if (count < (store ? 5u : 4u))
        return fail("Malformed tensor call");
    const uint32_t space = tensor_pointer_space(full);
    const Descriptor d = descriptor(0);
    std::vector<nir_def *> indices;
    if (rank && !read_tensor_indices(operand(2), rank, width, is_signed, indices) && op != TensorOp::DataPointer)
        return fail("Unresolved tensor index");
    nir_def *stored = store ? get_val(operand(4)) : nullptr;
    const unsigned lanes = load ? value_num_components(mod, inst.type_id) : store ? stored->num_components : 1u;
    const unsigned lane_bits = load ? scalar_bit_size(mod, inst.type_id) : store ? stored->bit_size : 0u;
    nir_def *element_bits = nullptr;
    if (op == TensorOp::DataPointer) {
        uint64_t code = 0u;
        const unsigned bits = constant(3, code) ? tensor_element_bits(code) : 0u;
        element_bits = bits ? nir_imm_int(&b, static_cast<int>(bits)) : load_field(d, bits_field(), 32);
    } else {
        // Packed four-bit elements travel as bytes, so only the descriptor knows their size.
        element_bits =
            lane_bits == 8u ? load_field(d, bits_field(), 32) : nir_imm_int(&b, static_cast<int>(lane_bits));
    }
    nir_def *address = load_field(d, data_field(), 64);
    if (!indices.empty())
        address = nir_iadd(&b, address, to_bytes(distance(d, indices), element_bits));
    if (is_32bit_addrspace(space)) {
        address = nir_u2u32(&b, address);
        if (space == kAddrSpacePrivate)
            mark_scratch_untracked();
    }
    if (op == TensorOp::DataPointer) {
        ptr_addrspace[inst.result_val] = space;
        bind_val(inst.result_val, address);
        return true;
    }

    const uint32_t align = lane_bits / 8u;
    if (load) {
        nir_def *value = space == kAddrSpacePrivate       ? emit_load_scratch(&b, lanes, lane_bits, address, align)
                         : space == kAddrSpaceThreadgroup ? emit_load_shared(&b, lanes, lane_bits, address, align)
                                                          : emit_load_global(&b,
                                                                             lanes,
                                                                             lane_bits,
                                                                             address,
                                                                             align,
                                                                             space == kAddrSpaceConstant);
        bind_val(inst.result_val, value);
    } else if (space == kAddrSpacePrivate) {
        emit_store_scratch(&b, stored, address, align);
    } else if (space == kAddrSpaceThreadgroup) {
        emit_store_shared(&b, stored, address, align);
    } else {
        emit_store_global(&b, stored, address, align);
    }
    return true;
}

} // namespace nvair
