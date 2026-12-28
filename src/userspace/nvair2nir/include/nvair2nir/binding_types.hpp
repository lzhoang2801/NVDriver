//
// binding_types.hpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVAIR2NIR_BINDING_TYPES_HPP
#define NVAIR2NIR_BINDING_TYPES_HPP

#include "nvair2nir.h"

#include <cstddef>
#include <iterator>
#include <cstdint>
#include <string_view>

namespace nvair {

// The shader POD stores indices into these tables. Zero denotes missing type metadata.
inline constexpr std::string_view texture_types[] {
    "",
    "texture1d",
    "texture1d_array",
    "texture2d",
    "texture2d_array",
    "texture2d_ms",
    "texture2d_ms_array",
    "texturecube",
    "texturecube_array",
    "texture3d",
    "texture_buffer",
    "depth2d",
    "depth2d_array",
    "depth2d_ms",
    "depth2d_ms_array",
    "depthcube",
    "depthcube_array",
};

inline constexpr std::string_view binding_types[] {
    "",         "bool",     "bool2",    "bool3",    "bool4",    "char",     "char2",    "char3",    "char4",
    "uchar",    "uchar2",   "uchar3",   "uchar4",   "short",    "short2",   "short3",   "short4",   "ushort",
    "ushort2",  "ushort3",  "ushort4",  "int",      "int2",     "int3",     "int4",     "uint",     "uint2",
    "uint3",    "uint4",    "long",     "long2",    "long3",    "long4",    "ulong",    "ulong2",   "ulong3",
    "ulong4",   "half",     "half2",    "half3",    "half4",    "float",    "float2",   "float3",   "float4",
    "bfloat",   "bfloat2",  "bfloat3",  "bfloat4",  "unknown",  "half2x2",  "half2x3",  "half2x4",  "half3x2",
    "half3x3",  "half3x4",  "half4x2",  "half4x3",  "half4x4",  "float2x2", "float2x3", "float2x4", "float3x2",
    "float3x3", "float3x4", "float4x2", "float4x3", "float4x4", "void",
};

template <size_t N> constexpr uint8_t binding_index(const std::string_view (&names)[N], std::string_view name) {
    static_assert(N <= UINT8_MAX);
    for (uint8_t i = 1; i < N; ++i)
        if (names[i] == name)
            return i;
    return 0;
}

inline constexpr uint8_t void_binding_type = binding_index(binding_types, "void");

inline bool valid_binding_type(const NVAirBinding &binding) {
    if (!binding.array_size || binding.data_type >= std::size(binding_types))
        return false;
    if (binding.data_type == void_binding_type)
        return binding.kind == NVAIR_BINDING_BUFFER &&
               !binding.elem_size &&
               !binding.alignment &&
               (binding.address_space == NVAIR_ADDRESS_SPACE_DEVICE ||
                binding.address_space == NVAIR_ADDRESS_SPACE_CONSTANT);
    if (binding.kind == NVAIR_BINDING_TEXTURE)
        return binding.texture.shape < std::size(texture_types);
    if (binding.kind == NVAIR_BINDING_BUFFER && binding.data_type && binding.elem_size && !binding.alignment)
        return false;
    return !(binding.alignment & (binding.alignment - 1));
}

inline uint8_t binding_data_type(std::string_view type) {
    const bool is_void = type == "void";
    while (type.starts_with(' '))
        type.remove_prefix(1);
    while (type.ends_with(' '))
        type.remove_suffix(1);
    if (type.starts_with("packed_"))
        type.remove_prefix(sizeof("packed_") - 1);
    // Older AIR uses integer widths instead of the Metal element spellings.
    constexpr struct {
        std::string_view air, metal;
    } aliases[] {
        {"i8", "char"},
        {"u8", "uchar"},
        {"i16", "short"},
        {"u16", "ushort"},
        {"i32", "int"},
        {"u32", "uint"},
        {"i64", "long"},
        {"u64", "ulong"},
    };
    for (const auto &alias : aliases)
        if (type == alias.air)
            return binding_index(binding_types, alias.metal);
    const auto index = binding_index(binding_types, type);
    return index == void_binding_type && !is_void ? 0 : index;
}

struct TextureType {
    std::string_view shape;
    std::string_view element;
};

inline TextureType texture_type(std::string_view type) {
    if (type.starts_with("array<"))
        type.remove_prefix(sizeof("array<") - 1);
    const size_t lt = type.find('<');
    if (lt == std::string_view::npos)
        return {type, {}};
    const auto shape = type.substr(0, lt);
    type.remove_prefix(lt + 1);
    const size_t end = type.find_first_of(",>");
    return {shape, end == std::string_view::npos ? std::string_view {} : type.substr(0, end)};
}

}

#endif
