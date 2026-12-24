//
// air_metallib.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvair_internal.hpp"

#include <cstring>

namespace nvair {

static constexpr uint32_t make_fourcc(char a, char b, char c, char d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

static constexpr uint32_t kMagicMtlb = make_fourcc('M', 'T', 'L', 'B');
static constexpr uint32_t kTagName = make_fourcc('N', 'A', 'M', 'E');
static constexpr uint32_t kTagType = make_fourcc('T', 'Y', 'P', 'E');
static constexpr uint32_t kTagTess = make_fourcc('T', 'E', 'S', 'S');
static constexpr uint32_t kTagHash = make_fourcc('H', 'A', 'S', 'H');
static constexpr uint32_t kTagMdsz = make_fourcc('M', 'D', 'S', 'Z');
static constexpr uint32_t kTagOfft = make_fourcc('O', 'F', 'F', 'T');
static constexpr uint32_t kTagVers = make_fourcc('V', 'E', 'R', 'S');
static constexpr uint32_t kTagEndt = make_fourcc('E', 'N', 'D', 'T');

static uint16_t read_u16(const uint8_t *p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static uint64_t read_u64(const uint8_t *p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static NVAirStage map_mtlb_stage(uint8_t ftype) {
    switch (ftype) {
    case 0:
        return NVAIR_STAGE_VERTEX;
    case 1:
        return NVAIR_STAGE_FRAGMENT;
    case 2:
        return NVAIR_STAGE_COMPUTE;
    case 7:
        return NVAIR_STAGE_MESH;
    case 8:
        return NVAIR_STAGE_OBJECT;
    default:
        return NVAIR_STAGE_UNKNOWN;
    }
}

NVAirStatus parse_metallib_container(const uint8_t *data,
                                     size_t size,
                                     std::vector<MetallibSlice> &out_slices,
                                     std::string &out_err) {
    out_slices.clear();
    if (!data || size < 88) {
        out_err = "metallib buffer smaller than 88-byte header";
        return NVAIR_ERR_PARSE_METALLIB;
    }

    if (read_u32(data) != kMagicMtlb) {
        out_err = "invalid metallib magic";
        return NVAIR_ERR_PARSE_METALLIB;
    }

    const uint64_t fn_list_off = read_u64(data + 24);
    const uint64_t fn_list_sz = read_u64(data + 32);
    const uint64_t bc_base_off = read_u64(data + 72);
    const uint64_t bc_total_sz = read_u64(data + 80);

    if (fn_list_off > size || fn_list_sz > size - fn_list_off || fn_list_off + 4 > size) {
        out_err = "metallib function list range out of bounds";
        return NVAIR_ERR_PARSE_METALLIB;
    }
    if (bc_base_off > size || bc_total_sz > size - bc_base_off) {
        out_err = "metallib bitcode section out of bounds";
        return NVAIR_ERR_PARSE_METALLIB;
    }

    size_t pos = static_cast<size_t>(fn_list_off);
    const uint32_t expected_count = read_u32(data + pos);
    pos += 4;
    // FunctionListSize measures the entry table following the leading 4-byte entry count.
    const size_t fn_end = (fn_list_sz <= size - pos) ? (pos + static_cast<size_t>(fn_list_sz)) : size;

    out_slices.reserve(expected_count < 4096u ? expected_count : 64u);

    while (pos + 4 <= fn_end && out_slices.size() < expected_count) {
        const uint32_t group_sz = read_u32(data + pos);
        if (group_sz < 4 || group_sz > fn_end - pos) {
            break;
        }
        const size_t group_end = pos + group_sz;
        pos += 4;

        MetallibSlice slice {};
        slice.entry.stage = NVAIR_STAGE_UNKNOWN;
        uint64_t bc_rel_off = 0;
        uint64_t bc_len = 0;
        bool has_offt = false;
        bool has_mdsz = false;
        bool has_hash = false;

        while (pos + 4 <= group_end) {
            const uint32_t tag = read_u32(data + pos);
            pos += 4;
            if (tag == kTagEndt) {
                break;
            }
            if (pos + 2 > group_end) {
                out_err = "truncated metallib tag header";
                return NVAIR_ERR_PARSE_METALLIB;
            }
            const uint16_t tag_sz = read_u16(data + pos);
            pos += 2;
            if (tag_sz > group_end - pos) {
                out_err = "truncated metallib tag payload";
                return NVAIR_ERR_PARSE_METALLIB;
            }

            const uint8_t *payload = data + pos;
            if (tag == kTagName && tag_sz > 0) {
                size_t len = tag_sz;
                while (len > 0 && payload[len - 1] == 0) {
                    --len;
                }
                if (len >= sizeof(slice.entry.name)) {
                    len = sizeof(slice.entry.name) - 1;
                }
                std::memcpy(slice.entry.name, payload, len);
                slice.entry.name[len] = '\0';
            } else if (tag == kTagType && tag_sz >= 1) {
                slice.entry.stage = map_mtlb_stage(payload[0]);
            } else if (tag == kTagTess && tag_sz == 1) {
                constexpr unsigned typeBits = 2;
                slice.entry.patch_type = payload[0] & ((1u << typeBits) - 1u);
                slice.entry.patch_points = payload[0] >> typeBits;
            } else if (tag == kTagHash && tag_sz >= 32) {
                std::memcpy(slice.entry.sha256, payload, 32);
                has_hash = true;
            } else if (tag == kTagMdsz && tag_sz >= 8) {
                bc_len = read_u64(payload);
                has_mdsz = true;
            } else if (tag == kTagOfft && tag_sz >= 24) {
                bc_rel_off = read_u64(payload + 16);
                has_offt = true;
            } else if (tag == kTagVers && tag_sz >= 8) {
                slice.entry.air_version[0] = read_u16(payload + 0);
                slice.entry.air_version[1] = read_u16(payload + 2);
                slice.entry.lang_version[0] = read_u16(payload + 4);
                slice.entry.lang_version[1] = read_u16(payload + 6);
            }

            pos += tag_sz;
        }
        pos = group_end;

        if (!has_offt || !has_mdsz) {
            continue;
        }
        if (bc_rel_off > bc_total_sz || bc_len > bc_total_sz - bc_rel_off) {
            out_err = "metallib entry bitcode slice out of bounds";
            return NVAIR_ERR_PARSE_METALLIB;
        }

        slice.entry.bitcode_offset = bc_base_off + bc_rel_off;
        slice.entry.bitcode_size = bc_len;
        slice.bitcode_ptr = data + slice.entry.bitcode_offset;
        slice.bitcode_size = static_cast<size_t>(bc_len);
        if (!has_hash) {
            nvair_sha256(slice.bitcode_ptr, slice.bitcode_size, slice.entry.sha256);
        }
        out_slices.push_back(slice);
    }

    if (out_slices.empty()) {
        out_err = "metallib contains no valid bitcode entries";
        return NVAIR_ERR_PARSE_METALLIB;
    }
    return NVAIR_OK;
}

}
