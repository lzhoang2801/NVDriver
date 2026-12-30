//
// air_lower_integer.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

namespace nvair {

bool AirToNirConverter::lower_integer_call(const AirInst &inst, const std::string &name) {
    const std::string_view full(name);
    const auto prefix = full.find('.');
    if (prefix == std::string_view::npos)
        return false;
    const auto dot = full.find('.', prefix + 1);
    if (dot == std::string_view::npos)
        return false;
    const auto op = full.substr(0, dot);
    const bool swap = op == "llvm.bswap" || op == "air.bswap";
    const bool extract = op == "air.extract_bits", insert = op == "air.insert_bits";
    const bool half = op == "air.hadd", high = op == "air.mad_hi";
    const bool absDiff = op == "air.abs_diff";
    if (!swap &&
        !extract &&
        !insert &&
        !half &&
        !high &&
        !absDiff &&
        op != "air.min3" &&
        op != "air.max3" &&
        op != "air.median3")
        return false;
    auto reject = [&] {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Invalid integer intrinsic: " + name;
        return true;
    };
    if (inst.type_id >= mod.types.size())
        return reject();
    const auto &ty = mod.types[inst.type_id];
    const bool vector = ty.kind == TypeKind::Vector;
    const auto elem = vector ? ty.elem_type : inst.type_id;
    if (elem >= mod.types.size() || mod.types[elem].kind != TypeKind::Integer)
        return reject();
    const unsigned bits = mod.types[elem].bit_width;
    const auto lanes = vector ? ty.num_elems : 1;
    if ((bits != 8 && bits != 16 && bits != 32 && bits != 64) ||
        (swap && bits == 8) ||
        (vector && lanes != 2 && lanes != 3 && lanes != 4 && lanes != 8 && lanes != 16))
        return reject();
    const auto suffix = (vector ? "v" + std::to_string(lanes) : "") + "i" + std::to_string(bits);
    const bool sign = full.substr(dot) == ".s." + suffix;
    if (swap ? full.substr(dot) != "." + suffix : !sign && full.substr(dot) != ".u." + suffix)
        return reject();
    const unsigned values = swap || extract ? 1 : insert || half || absDiff ? 2 : 3;
    const unsigned count = values + (extract || insert ? 2 : 0);
    if (inst.operands.size() != count + 1)
        return reject();
    nir_def *args[4] {};
    for (unsigned i = 0; i < count; ++i) {
        const auto id = inst.operands[i + 1];
        const auto *v = get_value(mod, &fn, id);
        if (!v || v->type_id >= mod.types.size())
            return reject();
        const auto &type = mod.types[v->type_id];
        if (i < values ? v->type_id != inst.type_id : type.kind != TypeKind::Integer || type.bit_width != 32)
            return reject();
        args[i] = get_val(id);
        if (i < values && (args[i]->num_components != lanes || args[i]->bit_size != bits))
            return reject();
    }
    auto *x = args[0], *y = args[1], *z = args[2];
    nir_def *result = nullptr;
    if (swap && bits == 32) {
        static constexpr uint32_t kReverseBytes = 0x0123u;
        result = nir_prmt_nv(&b, nir_imm_int(&b, kReverseBytes), x, x);
    } else if (swap) {
        for (unsigned i = 0; i < bits; i += CHAR_BIT) {
            auto *byte = nir_iand_imm(&b, nir_ushr_imm(&b, x, i), UINT8_MAX);
            auto *word = nir_ishl_imm(&b, byte, bits - CHAR_BIT - i);
            result = result ? nir_ior(&b, result, word) : word;
        }
    } else if (extract && bits == 32) {
        // Mesa adds offset and width as signed ints during constant folding.
        auto *offset = nir_umin_imm(&b, y, bits);
        auto *width = nir_umin(&b, z, nir_isub_imm(&b, bits, offset));
        result = sign ? nir_ibitfield_extract(&b, x, offset, width) : nir_ubitfield_extract(&b, x, offset, width);
    } else if (extract || insert) {
        auto *offset = args[values], *width = args[values + 1];
        auto *shift = nir_isub(&b, nir_imm_int(&b, bits), width);
        auto *empty = nir_ieq_imm(&b, width, 0);
        auto *zero = nir_imm_zero(&b, static_cast<unsigned>(lanes), bits);
        if (extract) {
            auto *field = nir_ishl(&b, nir_ushr(&b, x, offset), shift);
            result = nir_bcsel(&b, empty, zero, sign ? nir_ishr(&b, field, shift) : nir_ushr(&b, field, shift));
        } else {
            auto *mask = nir_ushr(&b, nir_imm_intN_t(&b, -1, bits), shift);
            auto *placed = nir_ishl(&b, mask, offset);
            auto *merged =
                nir_ior(&b, nir_iand(&b, x, nir_inot(&b, placed)), nir_iand(&b, nir_ishl(&b, y, offset), placed));
            result = nir_bcsel(&b, empty, x, merged);
        }
    } else if (absDiff) {
        result = sign ? nir_iabs_diff(&b, x, y) : nir_uabs_diff(&b, x, y);
    } else if (half) {
        auto *diff = nir_ixor(&b, x, y);
        result = nir_iadd(&b, nir_iand(&b, x, y), sign ? nir_ishr_imm(&b, diff, 1) : nir_ushr_imm(&b, diff, 1));
    } else if (high) {
        nir_def *product;
        if (bits < 32) {
            auto *wide = nir_imul(&b, coerce_bits(&b, x, 32, sign), coerce_bits(&b, y, 32, sign));
            product = coerce_bits(&b, nir_ushr_imm(&b, wide, bits), bits, false);
        } else {
            product = sign ? nir_imul_high(&b, x, y) : nir_umul_high(&b, x, y);
        }
        result = nir_iadd(&b, product, z);
    } else {
        auto min = [&](nir_def *a, nir_def *c) { return sign ? nir_imin(&b, a, c) : nir_umin(&b, a, c); };
        auto max = [&](nir_def *a, nir_def *c) { return sign ? nir_imax(&b, a, c) : nir_umax(&b, a, c); };
        result = op == "air.min3"   ? min(min(x, y), z)
                 : op == "air.max3" ? max(max(x, y), z)
                                    : min(max(x, y), max(min(x, y), z));
    }
    bind_val(inst.result_val, result);
    return true;
}

}
