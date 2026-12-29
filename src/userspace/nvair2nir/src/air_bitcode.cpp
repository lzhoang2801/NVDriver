//
// air_bitcode.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvair_internal.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace nvair {

static constexpr uint32_t kBitcodeWrapperMagic = 0x0B17C0DEu;

static constexpr uint32_t kInstLoadAtomic = 41;
static constexpr uint32_t kInstStoreAtomicOld = 42;
static constexpr uint32_t kInstStoreAtomic = 45;
static constexpr uint32_t kInstAtomicRmw = 59;
static constexpr uint32_t kAttrByVal = 3;

enum BlockId : uint32_t {
    BLK_BLOCKINFO = 0,
    BLK_MODULE = 8,
    BLK_PARAMATTR = 9,
    BLK_PARAMATTR_GROUP = 10,
    BLK_CONSTANTS = 11,
    BLK_FUNCTION = 12,
    BLK_IDENTIFICATION = 13,
    BLK_VALUE_SYMTAB = 14,
    BLK_METADATA = 15,
    BLK_METADATA_ATTACHMENT = 16,
    BLK_TYPE_NEW = 17,
    BLK_USELIST = 18,
    BLK_MODULE_STRTAB = 19,
    BLK_STRTAB = 23,
};

enum FixedAbbrevId : uint32_t {
    ABBREV_END_BLOCK = 0,
    ABBREV_ENTER_SUBBLOCK = 1,
    ABBREV_DEFINE_ABBREV = 2,
    ABBREV_UNABBREV_RECORD = 3,
    ABBREV_FIRST_APP = 4,
};

enum AbbrevOpEnc : uint8_t {
    ENC_LITERAL = 0,
    ENC_FIXED = 1,
    ENC_VBR = 2,
    ENC_ARRAY = 3,
    ENC_CHAR6 = 4,
    ENC_BLOB = 5,
};

struct AbbrevOp {
    AbbrevOpEnc enc = ENC_LITERAL;
    uint64_t param = 0;
};

struct AbbrevDef {
    std::vector<AbbrevOp> ops;
};

struct BitReader {
    const uint8_t *data = nullptr;
    size_t size = 0;
    size_t bit_pos = 0;

    size_t total_bits() const { return size * 8; }
    bool eof() const { return bit_pos >= total_bits(); }

    bool read_bits(unsigned n, uint64_t &out) {
        if (n == 0) {
            out = 0;
            return true;
        }
        if (n > 64 || bit_pos + n > total_bits()) {
            return false;
        }
        uint64_t result = 0;
        unsigned shift = 0;
        while (n > 0) {
            const size_t byte_idx = bit_pos >> 3;
            const unsigned bit_off = static_cast<unsigned>(bit_pos & 7u);
            const unsigned avail = 8u - bit_off;
            const unsigned take = (n < avail) ? n : avail;
            const uint64_t mask = (1ULL << take) - 1ULL;
            const uint64_t bits = (static_cast<uint64_t>(data[byte_idx]) >> bit_off) & mask;
            result |= (bits << shift);
            bit_pos += take;
            shift += take;
            n -= take;
        }
        out = result;
        return true;
    }

    bool read_vbr(unsigned width, uint64_t &out) {
        if (width < 2 || width > 32) {
            return false;
        }
        const uint64_t cont_bit = 1ULL << (width - 1);
        const uint64_t val_mask = cont_bit - 1ULL;
        uint64_t result = 0;
        unsigned shift = 0;
        for (unsigned iter = 0; iter < 16; ++iter) {
            uint64_t chunk = 0;
            if (!read_bits(width, chunk)) {
                return false;
            }
            if (shift < 64) {
                result |= (chunk & val_mask) << shift;
            }
            if ((chunk & cont_bit) == 0) {
                out = result;
                return true;
            }
            shift += (width - 1);
        }
        return false;
    }

    bool align32() {
        const size_t rem = bit_pos & 31u;
        if (rem != 0) {
            const size_t adv = 32u - rem;
            if (bit_pos + adv > total_bits()) {
                return false;
            }
            bit_pos += adv;
        }
        return true;
    }

    bool skip_words(uint32_t words) {
        const size_t bits = static_cast<size_t>(words) * 32u;
        if (bit_pos + bits > total_bits()) {
            return false;
        }
        bit_pos += bits;
        return true;
    }
};

static uint64_t decode_svbr(uint64_t v) {
    if ((v & 1ULL) == 0) {
        return v >> 1;
    }
    if (v == 1ULL) {
        return 1ULL << 63;
    }
    return static_cast<uint64_t>(-static_cast<int64_t>(v >> 1));
}

static char decode_char6(uint64_t v) {
    static const char kTable[65] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";
    return kTable[v & 63u];
}

static std::string ops_to_string(const std::vector<uint64_t> &ops, size_t start = 0) {
    std::string s;
    if (start < ops.size()) {
        s.reserve(ops.size() - start);
        for (size_t i = start; i < ops.size(); ++i) {
            s.push_back(static_cast<char>(ops[i] & 0xFFu));
        }
    }
    return s;
}

struct BitcodeParser {
    BitReader br;
    AirModule &mod;
    std::string &err;
    NVAirStatus error_status = NVAIR_ERR_PARSE_BITCODE;
    std::string strtab;
    uint32_t module_version = 0;
    std::unordered_map<uint32_t, std::vector<AbbrevDef>> blockinfo_abbrevs;
    uint32_t next_func_def_idx = 0;

    BitcodeParser(const uint8_t *d, size_t s, AirModule &m, std::string &e) : br {d, s, 32}, mod(m), err(e) {}

    bool read_abbrev_def(AbbrevDef &def) {
        uint64_t num_ops = 0;
        if (!br.read_vbr(5, num_ops) || num_ops > 1024) {
            err = "invalid DEFINE_ABBREV operand count";
            return false;
        }
        def.ops.clear();
        def.ops.reserve(static_cast<size_t>(num_ops));
        for (uint64_t i = 0; i < num_ops; ++i) {
            uint64_t is_lit = 0;
            if (!br.read_bits(1, is_lit)) {
                return false;
            }
            AbbrevOp op;
            if (is_lit) {
                op.enc = ENC_LITERAL;
                if (!br.read_vbr(8, op.param)) {
                    return false;
                }
            } else {
                uint64_t enc = 0;
                if (!br.read_bits(3, enc)) {
                    return false;
                }
                op.enc = static_cast<AbbrevOpEnc>(enc);
                if (op.enc == ENC_FIXED || op.enc == ENC_VBR) {
                    if (!br.read_vbr(5, op.param)) {
                        return false;
                    }
                }
            }
            def.ops.push_back(op);
        }
        return true;
    }

    bool read_abbrev_scalar(const AbbrevOp &op, uint64_t &out) {
        switch (op.enc) {
        case ENC_LITERAL:
            out = op.param;
            return true;
        case ENC_FIXED:
            return br.read_bits(static_cast<unsigned>(op.param), out);
        case ENC_VBR:
            return br.read_vbr(static_cast<unsigned>(op.param), out);
        case ENC_CHAR6: {
            uint64_t v = 0;
            if (!br.read_bits(6, v)) {
                return false;
            }
            out = static_cast<uint8_t>(decode_char6(v));
            return true;
        }
        default:
            return false;
        }
    }

    bool read_record(uint32_t abbrev_id,
                     const std::vector<AbbrevDef> &abbrevs,
                     uint32_t &out_code,
                     std::vector<uint64_t> &out_ops,
                     const uint8_t *&out_blob,
                     size_t &out_blob_len) {
        out_ops.clear();
        out_blob = nullptr;
        out_blob_len = 0;

        if (abbrev_id == ABBREV_UNABBREV_RECORD) {
            uint64_t code = 0;
            uint64_t n = 0;
            if (!br.read_vbr(6, code) || !br.read_vbr(6, n)) {
                err = "truncated UNABBREV_RECORD header";
                return false;
            }
            out_code = static_cast<uint32_t>(code);
            out_ops.resize(static_cast<size_t>(n));
            for (uint64_t i = 0; i < n; ++i) {
                if (!br.read_vbr(6, out_ops[static_cast<size_t>(i)])) {
                    err = "truncated UNABBREV_RECORD operand";
                    return false;
                }
            }
            return true;
        }

        const size_t idx = static_cast<size_t>(abbrev_id - ABBREV_FIRST_APP);
        if (idx >= abbrevs.size()) {
            err = "abbreviation id out of range";
            return false;
        }
        const AbbrevDef &def = abbrevs[idx];
        if (def.ops.empty()) {
            err = "empty abbreviation definition";
            return false;
        }

        uint64_t code = 0;
        if (!read_abbrev_scalar(def.ops[0], code)) {
            err = "failed to decode abbreviated record code";
            return false;
        }
        out_code = static_cast<uint32_t>(code);

        for (size_t i = 1; i < def.ops.size(); ++i) {
            const AbbrevOp &op = def.ops[i];
            if (op.enc == ENC_ARRAY) {
                if (i + 1 >= def.ops.size()) {
                    err = "malformed ARRAY abbreviation";
                    return false;
                }
                const AbbrevOp &elem_op = def.ops[++i];
                uint64_t count = 0;
                if (!br.read_vbr(6, count)) {
                    return false;
                }
                for (uint64_t k = 0; k < count; ++k) {
                    uint64_t v = 0;
                    if (!read_abbrev_scalar(elem_op, v)) {
                        return false;
                    }
                    out_ops.push_back(v);
                }
            } else if (op.enc == ENC_BLOB) {
                uint64_t len = 0;
                if (!br.read_vbr(6, len)) {
                    return false;
                }
                if (!br.align32()) {
                    return false;
                }
                const size_t byte_off = br.bit_pos >> 3;
                if (len > br.size - byte_off) {
                    err = "blob extends past end of bitcode";
                    return false;
                }
                out_blob = br.data + byte_off;
                out_blob_len = static_cast<size_t>(len);
                br.bit_pos += static_cast<size_t>(len) * 8u;
                if (!br.align32()) {
                    return false;
                }
            } else {
                uint64_t v = 0;
                if (!read_abbrev_scalar(op, v)) {
                    return false;
                }
                out_ops.push_back(v);
            }
        }
        return true;
    }

    bool enter_subblock(uint32_t &block_id, uint32_t &new_abbrev_width, uint32_t &block_words) {
        uint64_t bid = 0;
        uint64_t aw = 0;
        uint64_t words = 0;
        if (!br.read_vbr(8, bid) || !br.read_vbr(4, aw) || !br.align32() || !br.read_bits(32, words)) {
            err = "truncated ENTER_SUBBLOCK";
            return false;
        }
        block_id = static_cast<uint32_t>(bid);
        new_abbrev_width = static_cast<uint32_t>(aw);
        block_words = static_cast<uint32_t>(words);
        return true;
    }

    // Top-level STRTAB_BLOCK appears after MODULE_BLOCK in modern LLVM bitcode.
    bool prescan_strtab() {
        const size_t saved_pos = br.bit_pos;
        const uint32_t top_aw = 2;
        while (!br.eof()) {
            uint64_t id = 0;
            if (!br.read_bits(top_aw, id)) {
                break;
            }
            if (id != ABBREV_ENTER_SUBBLOCK) {
                break;
            }
            uint32_t bid = 0;
            uint32_t aw = 0;
            uint32_t words = 0;
            if (!enter_subblock(bid, aw, words)) {
                return false;
            }
            const size_t blk_end = br.bit_pos + static_cast<size_t>(words) * 32u;
            if (blk_end > br.total_bits()) {
                err = "top-level subblock length out of range";
                return false;
            }
            if (bid == BLK_STRTAB) {
                std::vector<AbbrevDef> abbrevs;
                std::vector<uint64_t> ops;
                while (br.bit_pos < blk_end) {
                    uint64_t rid = 0;
                    if (!br.read_bits(aw, rid)) {
                        return false;
                    }
                    if (rid == ABBREV_END_BLOCK) {
                        br.align32();
                        break;
                    }
                    if (rid == ABBREV_DEFINE_ABBREV) {
                        AbbrevDef def;
                        if (!read_abbrev_def(def)) {
                            return false;
                        }
                        abbrevs.push_back(std::move(def));
                    } else if (rid >= ABBREV_UNABBREV_RECORD) {
                        uint32_t code = 0;
                        const uint8_t *blob = nullptr;
                        size_t blob_len = 0;
                        if (!read_record(static_cast<uint32_t>(rid), abbrevs, code, ops, blob, blob_len)) {
                            return false;
                        }
                        if (code == 1 && blob) {
                            strtab.assign(reinterpret_cast<const char *>(blob), blob_len);
                        }
                    }
                }
            }
            br.bit_pos = blk_end;
        }
        br.bit_pos = saved_pos;
        return true;
    }

    uint32_t ensure_pointer_type(uint32_t elem_ty, uint32_t addrspace) {
        for (uint32_t i = 0; i < mod.types.size(); ++i) {
            if (mod.types[i].kind == TypeKind::Pointer &&
                mod.types[i].elem_type == elem_ty &&
                mod.types[i].addrspace == addrspace) {
                return i;
            }
        }
        AirType t;
        t.kind = TypeKind::Pointer;
        t.elem_type = elem_ty;
        t.addrspace = addrspace;
        mod.types.push_back(t);
        return static_cast<uint32_t>(mod.types.size() - 1);
    }

    bool parse_blockinfo(uint32_t aw, size_t blk_end) {
        uint32_t cur_bid = 0;
        std::vector<AbbrevDef> local_abbrevs;
        std::vector<uint64_t> ops;
        while (br.bit_pos < blk_end) {
            uint64_t id = 0;
            if (!br.read_bits(aw, id)) {
                return false;
            }
            if (id == ABBREV_END_BLOCK) {
                return br.align32();
            }
            if (id == ABBREV_DEFINE_ABBREV) {
                AbbrevDef def;
                if (!read_abbrev_def(def)) {
                    return false;
                }
                blockinfo_abbrevs[cur_bid].push_back(std::move(def));
            } else if (id >= ABBREV_UNABBREV_RECORD) {
                uint32_t code = 0;
                const uint8_t *blob = nullptr;
                size_t blob_len = 0;
                if (!read_record(static_cast<uint32_t>(id), local_abbrevs, code, ops, blob, blob_len)) {
                    return false;
                }
                if (code == 1 && !ops.empty()) {
                    cur_bid = static_cast<uint32_t>(ops[0]);
                }
            } else {
                err = "unexpected subblock in BLOCKINFO";
                return false;
            }
        }
        return true;
    }

    bool parse_type_block(uint32_t aw, size_t blk_end) {
        std::vector<AbbrevDef> abbrevs = blockinfo_abbrevs[BLK_TYPE_NEW];
        std::vector<uint64_t> ops;
        std::string pending_name;

        while (br.bit_pos < blk_end) {
            uint64_t id = 0;
            if (!br.read_bits(aw, id)) {
                return false;
            }
            if (id == ABBREV_END_BLOCK) {
                return br.align32();
            }
            if (id == ABBREV_DEFINE_ABBREV) {
                AbbrevDef def;
                if (!read_abbrev_def(def)) {
                    return false;
                }
                abbrevs.push_back(std::move(def));
                continue;
            }
            if (id == ABBREV_ENTER_SUBBLOCK) {
                uint32_t bid = 0, sub_aw = 0, words = 0;
                if (!enter_subblock(bid, sub_aw, words) || !br.skip_words(words)) {
                    return false;
                }
                continue;
            }

            uint32_t code = 0;
            const uint8_t *blob = nullptr;
            size_t blob_len = 0;
            if (!read_record(static_cast<uint32_t>(id), abbrevs, code, ops, blob, blob_len)) {
                return false;
            }

            switch (code) {
            case 1: // NUMENTRY
                if (!ops.empty()) {
                    mod.types.reserve(static_cast<size_t>(ops[0]));
                }
                break;
            case 2: { // VOID
                AirType t;
                t.kind = TypeKind::Void;
                mod.types.push_back(t);
                break;
            }
            case 3: { // FLOAT
                AirType t;
                t.kind = TypeKind::Float;
                t.bit_width = 32;
                mod.types.push_back(t);
                break;
            }
            case 4: { // DOUBLE
                AirType t;
                t.kind = TypeKind::Double;
                t.bit_width = 64;
                mod.types.push_back(t);
                break;
            }
            case 5: { // LABEL
                AirType t;
                t.kind = TypeKind::Label;
                mod.types.push_back(t);
                break;
            }
            case 6: { // OPAQUE
                AirType t;
                t.kind = TypeKind::Opaque;
                t.name = pending_name;
                pending_name.clear();
                mod.types.push_back(t);
                break;
            }
            case 7: { // INTEGER
                AirType t;
                t.kind = TypeKind::Integer;
                t.bit_width = ops.empty() ? 32u : static_cast<uint32_t>(ops[0]);
                mod.types.push_back(t);
                break;
            }
            case 8: { // POINTER
                AirType t;
                t.kind = TypeKind::Pointer;
                t.elem_type = ops.empty() ? kInvalidId : static_cast<uint32_t>(ops[0]);
                t.addrspace = ops.size() > 1 ? static_cast<uint32_t>(ops[1]) : 0u;
                mod.types.push_back(t);
                break;
            }
            case 9: { // FUNCTION_OLD
                AirType t;
                t.kind = TypeKind::Function;
                t.is_vararg = !ops.empty() && ops[0] != 0;
                if (ops.size() > 2) {
                    t.ret_type = static_cast<uint32_t>(ops[2]);
                    for (size_t i = 3; i < ops.size(); ++i) {
                        t.fields.push_back(static_cast<uint32_t>(ops[i]));
                    }
                }
                mod.types.push_back(t);
                break;
            }
            case 10: { // HALF
                AirType t;
                t.kind = TypeKind::Half;
                t.bit_width = 16;
                mod.types.push_back(t);
                break;
            }
            case 11: { // ARRAY
                AirType t;
                t.kind = TypeKind::Array;
                if (ops.size() >= 2) {
                    t.num_elems = ops[0];
                    t.elem_type = static_cast<uint32_t>(ops[1]);
                }
                mod.types.push_back(t);
                break;
            }
            case 12: { // VECTOR
                if (ops.size() < 2 || ops.size() > 3 || !ops[0] || ops[1] > UINT32_MAX) {
                    err = "invalid vector type record";
                    return false;
                }
                if (ops.size() == 3 && ops[2]) {
                    err = "Scalable vectors are unsupported in AIR";
                    error_status = NVAIR_ERR_UNSUPPORTED_IR;
                    return false;
                }
                AirType t;
                t.kind = TypeKind::Vector;
                t.num_elems = ops[0];
                t.elem_type = static_cast<uint32_t>(ops[1]);
                mod.types.push_back(t);
                break;
            }
            case 16: { // METADATA
                AirType t;
                t.kind = TypeKind::Metadata;
                mod.types.push_back(t);
                break;
            }
            case 17: { // X86_MMX
                AirType t;
                t.kind = TypeKind::Integer;
                t.bit_width = 64;
                mod.types.push_back(t);
                break;
            }
            case 18: { // STRUCT_ANON
                AirType t;
                t.kind = TypeKind::Struct;
                t.is_packed = !ops.empty() && ops[0] != 0;
                for (size_t i = 1; i < ops.size(); ++i) {
                    t.fields.push_back(static_cast<uint32_t>(ops[i]));
                }
                mod.types.push_back(t);
                break;
            }
            case 19: // STRUCT_NAME
                pending_name = ops_to_string(ops);
                break;
            case 20: { // STRUCT_NAMED
                AirType t;
                t.kind = TypeKind::Struct;
                t.name = pending_name;
                pending_name.clear();
                t.is_packed = !ops.empty() && ops[0] != 0;
                for (size_t i = 1; i < ops.size(); ++i) {
                    t.fields.push_back(static_cast<uint32_t>(ops[i]));
                }
                mod.types.push_back(t);
                break;
            }
            case 21: { // FUNCTION
                AirType t;
                t.kind = TypeKind::Function;
                t.is_vararg = !ops.empty() && ops[0] != 0;
                if (ops.size() > 1) {
                    t.ret_type = static_cast<uint32_t>(ops[1]);
                    for (size_t i = 2; i < ops.size(); ++i) {
                        t.fields.push_back(static_cast<uint32_t>(ops[i]));
                    }
                }
                mod.types.push_back(t);
                break;
            }
            case 22: { // TOKEN
                AirType t;
                t.kind = TypeKind::Token;
                mod.types.push_back(t);
                break;
            }
            case 23: { // BFLOAT
                AirType t;
                t.kind = TypeKind::BFloat;
                t.bit_width = 16;
                mod.types.push_back(t);
                break;
            }
            case 25: { // OPAQUE_POINTER
                AirType t;
                t.kind = TypeKind::OpaquePointer;
                t.addrspace = ops.empty() ? 0u : static_cast<uint32_t>(ops[0]);
                mod.types.push_back(t);
                break;
            }
            default: {
                AirType t;
                t.kind = TypeKind::Opaque;
                mod.types.push_back(t);
                break;
            }
            }
        }
        return true;
    }

    bool parse_constants_block(uint32_t aw, size_t blk_end, std::vector<AirValue> &dst_vals) {
        std::vector<AbbrevDef> abbrevs = blockinfo_abbrevs[BLK_CONSTANTS];
        std::vector<uint64_t> ops;
        uint32_t cur_ty = kInvalidId;

        while (br.bit_pos < blk_end) {
            uint64_t id = 0;
            if (!br.read_bits(aw, id)) {
                return false;
            }
            if (id == ABBREV_END_BLOCK) {
                return br.align32();
            }
            if (id == ABBREV_DEFINE_ABBREV) {
                AbbrevDef def;
                if (!read_abbrev_def(def)) {
                    return false;
                }
                abbrevs.push_back(std::move(def));
                continue;
            }
            if (id == ABBREV_ENTER_SUBBLOCK) {
                uint32_t bid = 0, sub_aw = 0, words = 0;
                if (!enter_subblock(bid, sub_aw, words) || !br.skip_words(words)) {
                    return false;
                }
                continue;
            }

            uint32_t code = 0;
            const uint8_t *blob = nullptr;
            size_t blob_len = 0;
            if (!read_record(static_cast<uint32_t>(id), abbrevs, code, ops, blob, blob_len)) {
                return false;
            }

            if (code == 1) { // SETTYPE
                cur_ty = ops.empty() ? kInvalidId : static_cast<uint32_t>(ops[0]);
                continue;
            }

            AirValue v;
            v.type_id = cur_ty;
            switch (code) {
            case 2: // NULL
                v.kind = ValueKind::ConstNull;
                break;
            case 3:  // UNDEF
            case 26: // POISON
                v.kind = ValueKind::ConstUndef;
                break;
            case 4: // INTEGER
                v.kind = ValueKind::ConstInt;
                v.int_val = ops.empty() ? 0ULL : decode_svbr(ops[0]);
                break;
            case 5: // WIDE_INTEGER
                v.kind = ValueKind::ConstInt;
                v.int_val = ops.empty() ? 0ULL : decode_svbr(ops[0]);
                break;
            case 6: // FLOAT
                v.kind = ValueKind::ConstFloat;
                v.float_bits = ops.empty() ? 0ULL : ops[0];
                break;
            case 7: // AGGREGATE
                v.kind = ValueKind::ConstAggregate;
                for (uint64_t elem : ops) {
                    v.elements.push_back(static_cast<uint32_t>(elem));
                }
                break;
            case 8: // STRING
            case 9: // CSTRING
                v.kind = ValueKind::ConstData;
                for (uint64_t ch : ops) {
                    v.data_elems.push_back(ch & 0xFFu);
                }
                if (code == 9) {
                    v.data_elems.push_back(0);
                }
                break;
            case 22: // DATA
                v.kind = ValueKind::ConstData;
                v.data_elems = ops;
                break;
            case 10: // CE_BINOP
            case 11: // CE_CAST
            case ConstOldGep:
            case 13: // CE_SELECT
            case 14: // CE_EXTRACTELT
            case 15: // CE_INSERTELT
            case 16: // CE_SHUFFLEVEC
            case 17: // CE_CMP
            case ConstInboundsGep:
            case ConstOldInrangeGep:
            case ConstInrangeGep:
            case ConstGep:
            case 25: // CE_UNOP
            case 27: // DSO_LOCAL_EQUIVALENT
                v.kind = ValueKind::ConstExpr;
                v.expr_op = code;
                if (!ops.empty()) {
                    v.expr_subop = static_cast<uint32_t>(ops[0]);
                }
                for (uint64_t o : ops) {
                    v.expr_operands.push_back(static_cast<uint32_t>(o));
                }
                break;
            default:
                v.kind = ValueKind::ConstUndef;
                break;
            }
            dst_vals.push_back(std::move(v));
        }
        return true;
    }

    bool parse_metadata_block(uint32_t aw, size_t blk_end, bool record_to_module) {
        std::vector<AbbrevDef> abbrevs = blockinfo_abbrevs[BLK_METADATA];
        std::vector<uint64_t> ops;
        std::string pending_md_name;

        while (br.bit_pos < blk_end) {
            uint64_t id = 0;
            if (!br.read_bits(aw, id)) {
                return false;
            }
            if (id == ABBREV_END_BLOCK) {
                return br.align32();
            }
            if (id == ABBREV_DEFINE_ABBREV) {
                AbbrevDef def;
                if (!read_abbrev_def(def)) {
                    return false;
                }
                abbrevs.push_back(std::move(def));
                continue;
            }
            if (id == ABBREV_ENTER_SUBBLOCK) {
                uint32_t bid = 0, sub_aw = 0, words = 0;
                if (!enter_subblock(bid, sub_aw, words) || !br.skip_words(words)) {
                    return false;
                }
                continue;
            }

            uint32_t code = 0;
            const uint8_t *blob = nullptr;
            size_t blob_len = 0;
            if (!read_record(static_cast<uint32_t>(id), abbrevs, code, ops, blob, blob_len)) {
                return false;
            }
            if (!record_to_module) {
                continue;
            }

            switch (code) {
            case 1: { // METADATA_STRING_OLD
                AirMetadata md;
                md.kind = MdKind::String;
                md.str = blob ? std::string(reinterpret_cast<const char *>(blob), blob_len) : ops_to_string(ops);
                mod.metadata.push_back(std::move(md));
                break;
            }
            case 2: { // METADATA_VALUE
                AirMetadata md;
                md.kind = MdKind::Value;
                if (ops.size() >= 2) {
                    md.value_type_id = static_cast<uint32_t>(ops[0]);
                    md.value_id = static_cast<uint32_t>(ops[1]);
                }
                mod.metadata.push_back(std::move(md));
                break;
            }
            case 3: // METADATA_NODE
            case 5: // METADATA_DISTINCT_NODE
            {
                AirMetadata md;
                md.kind = MdKind::Tuple;
                for (uint64_t o : ops) {
                    md.operands.push_back(static_cast<uint32_t>(o));
                }
                mod.metadata.push_back(std::move(md));
                break;
            }
            case 4: // METADATA_NAME
                pending_md_name = ops_to_string(ops);
                break;
            case 6:  // METADATA_KIND
            case 9:  // METADATA_OLD_FN_NODE
            case 11: // METADATA_ATTACHMENT
            case 36: // METADATA_GLOBAL_DECL_ATTACHMENT
            case 38: // METADATA_INDEX_OFFSET
            case 39: // METADATA_INDEX
                break;
            case 8: { // METADATA_OLD_NODE
                AirMetadata md;
                md.kind = MdKind::Tuple;
                for (size_t i = 0; i + 1 < ops.size(); i += 2) {
                    AirMetadata vm;
                    vm.kind = MdKind::Value;
                    vm.value_type_id = static_cast<uint32_t>(ops[i]);
                    vm.value_id = static_cast<uint32_t>(ops[i + 1]);
                    mod.metadata.push_back(std::move(vm));
                    md.operands.push_back(static_cast<uint32_t>(mod.metadata.size()));
                }
                mod.metadata.push_back(std::move(md));
                break;
            }
            case 10: { // METADATA_NAMED_NODE
                std::vector<uint32_t> refs;
                refs.reserve(ops.size());
                for (uint64_t o : ops) {
                    refs.push_back(static_cast<uint32_t>(o));
                }
                mod.named_metadata[pending_md_name] = std::move(refs);
                pending_md_name.clear();
                break;
            }
            case 35: { // METADATA_STRINGS (packed string table with VBR-6 length prefix)
                if (ops.size() < 2 || !blob) {
                    break;
                }
                const uint64_t num_strings = ops[0];
                const size_t str_data_off = static_cast<size_t>(ops[1]);
                if (str_data_off > blob_len) {
                    err = "METADATA_STRINGS offset exceeds blob size";
                    return false;
                }
                BitReader lbr {blob, str_data_off, 0};
                size_t cur_str_off = str_data_off;
                for (uint64_t s = 0; s < num_strings; ++s) {
                    uint64_t slen = 0;
                    if (!lbr.read_vbr(6, slen)) {
                        err = "failed decoding METADATA_STRINGS length";
                        return false;
                    }
                    if (slen > blob_len - cur_str_off) {
                        err = "METADATA_STRINGS entry exceeds blob";
                        return false;
                    }
                    AirMetadata md;
                    md.kind = MdKind::String;
                    md.str.assign(reinterpret_cast<const char *>(blob + cur_str_off), static_cast<size_t>(slen));
                    mod.metadata.push_back(std::move(md));
                    cur_str_off += static_cast<size_t>(slen);
                }
                break;
            }
            default: {
                // Keep metadata ID indices aligned across debug-info records.
                AirMetadata md;
                md.kind = MdKind::Null;
                mod.metadata.push_back(std::move(md));
                break;
            }
            }
        }
        return true;
    }

    bool parse_value_symtab(uint32_t aw, size_t blk_end) {
        std::vector<AbbrevDef> abbrevs = blockinfo_abbrevs[BLK_VALUE_SYMTAB];
        std::vector<uint64_t> ops;
        while (br.bit_pos < blk_end) {
            uint64_t id = 0;
            if (!br.read_bits(aw, id)) {
                return false;
            }
            if (id == ABBREV_END_BLOCK) {
                return br.align32();
            }
            if (id == ABBREV_DEFINE_ABBREV) {
                AbbrevDef def;
                if (!read_abbrev_def(def)) {
                    return false;
                }
                abbrevs.push_back(std::move(def));
                continue;
            }
            uint32_t code = 0;
            const uint8_t *blob = nullptr;
            size_t blob_len = 0;
            if (!read_record(static_cast<uint32_t>(id), abbrevs, code, ops, blob, blob_len)) {
                return false;
            }
            if (code == 1 && ops.size() >= 2) { // VST_CODE_ENTRY
                const uint32_t vid = static_cast<uint32_t>(ops[0]);
                const std::string name = ops_to_string(ops, 1);
                if (vid < mod.values.size() && mod.values[vid].name.empty()) {
                    mod.values[vid].name = name;
                    if (mod.values[vid].kind == ValueKind::Function &&
                        mod.values[vid].func_index < mod.functions.size() &&
                        mod.functions[mod.values[vid].func_index].name.empty()) {
                        mod.functions[mod.values[vid].func_index].name = name;
                    }
                }
            }
        }
        return true;
    }

    uint32_t infer_pointee_type(uint32_t ptr_val_id, const AirFunction &fn) const {
        const AirValue *pv = get_value(mod, &fn, ptr_val_id);
        if (!pv || pv->type_id >= mod.types.size()) {
            return kInvalidId;
        }
        const AirType &pt = mod.types[pv->type_id];
        if (pt.kind == TypeKind::Pointer) {
            return pt.elem_type;
        }
        return kInvalidId;
    }

    uint32_t infer_ptr_addrspace(uint32_t ptr_val_id, const AirFunction &fn) const {
        const AirValue *pv = get_value(mod, &fn, ptr_val_id);
        if (!pv || pv->type_id >= mod.types.size()) {
            return 0;
        }
        const AirType &pt = mod.types[pv->type_id];
        if (pt.kind == TypeKind::Pointer || pt.kind == TypeKind::OpaquePointer) {
            return pt.addrspace;
        }
        return pv->addrspace;
    }

    uint32_t infer_gep_result_type(uint32_t base_elem_ty,
                                   uint32_t addrspace,
                                   const std::vector<uint32_t> &idx_vals,
                                   const AirFunction &fn) {
        if (base_elem_ty >= mod.types.size()) {
            return ensure_pointer_type(kInvalidId, addrspace);
        }
        uint32_t cur = base_elem_ty;
        for (size_t i = 1; i < idx_vals.size(); ++i) {
            if (cur >= mod.types.size()) {
                break;
            }
            const AirType &t = mod.types[cur];
            if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                cur = t.elem_type;
            } else if (t.kind == TypeKind::Struct) {
                const AirValue *iv = get_value(mod, &fn, idx_vals[i]);
                uint64_t field = 0;
                if (iv && iv->kind == ValueKind::ConstInt) {
                    field = iv->int_val;
                } else if (iv && iv->kind == ValueKind::ConstNull) {
                    field = 0;
                }
                if (field < t.fields.size()) {
                    cur = t.fields[static_cast<size_t>(field)];
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        return ensure_pointer_type(cur, addrspace);
    }

    bool parse_function_block(uint32_t aw, size_t blk_end) {
        while (next_func_def_idx < mod.functions.size() && mod.functions[next_func_def_idx].is_declaration) {
            ++next_func_def_idx;
        }
        if (next_func_def_idx >= mod.functions.size()) {
            br.bit_pos = blk_end;
            return true;
        }
        AirFunction &fn = mod.functions[next_func_def_idx++];
        fn.module_val_base = static_cast<uint32_t>(mod.values.size());

        // Populate argument values first so they immediately follow module values.
        if (fn.func_type_id < mod.types.size()) {
            const AirType &ft = mod.types[fn.func_type_id];
            for (uint32_t a = 0; a < ft.fields.size(); ++a) {
                AirValue av;
                av.kind = ValueKind::Argument;
                av.type_id = ft.fields[a];
                av.arg_index = a;
                if (av.type_id < mod.types.size() && (mod.types[av.type_id].kind == TypeKind::Pointer ||
                                                      mod.types[av.type_id].kind == TypeKind::OpaquePointer)) {
                    av.addrspace = mod.types[av.type_id].addrspace;
                }
                const uint32_t vid = fn.module_val_base + static_cast<uint32_t>(fn.local_values.size());
                fn.local_values.push_back(std::move(av));
                fn.arg_vals.push_back(vid);
            }
        }

        uint32_t next_val_id = fn.module_val_base + static_cast<uint32_t>(fn.local_values.size());

        auto ensure_val_slot = [&](uint32_t vid) -> AirValue * {
            if (vid < fn.module_val_base) {
                return &mod.values[vid];
            }
            const size_t loc = vid - fn.module_val_base;
            if (loc >= fn.local_values.size()) {
                fn.local_values.resize(loc + 1);
            }
            return &fn.local_values[loc];
        };

        // LLVM bitcode encodes operand IDs relative to next_val_id. If the decoded ID
        // is >= next_val_id (forward ref), an explicit type ID follows in the record.
        auto decode_val_type_pair =
            [&](const std::vector<uint64_t> &ops, size_t &op_idx, uint32_t &out_vid, uint32_t &out_ty) -> bool {
            if (op_idx >= ops.size()) {
                return false;
            }
            const uint32_t rel = static_cast<uint32_t>(ops[op_idx++]);
            const uint32_t vid = next_val_id - rel;
            out_vid = vid;
            if (vid >= next_val_id) {
                if (op_idx >= ops.size()) {
                    return false;
                }
                out_ty = static_cast<uint32_t>(ops[op_idx++]);
                AirValue *fv = ensure_val_slot(vid);
                fv->type_id = out_ty;
            } else {
                const AirValue *v = get_value(mod, &fn, vid);
                out_ty = v ? v->type_id : kInvalidId;
            }
            return true;
        };

        auto decode_val_id = [&](const std::vector<uint64_t> &ops, size_t &op_idx, uint32_t &out_vid) -> bool {
            if (op_idx >= ops.size()) {
                return false;
            }
            const uint32_t rel = static_cast<uint32_t>(ops[op_idx++]);
            out_vid = next_val_id - rel;
            if (out_vid >= next_val_id) {
                ensure_val_slot(out_vid);
            }
            return true;
        };

        std::vector<AbbrevDef> abbrevs = blockinfo_abbrevs[BLK_FUNCTION];
        std::vector<uint64_t> ops;
        uint32_t cur_bb = 0;

        auto ensure_bb = [&](uint32_t bb) {
            if (bb >= fn.blocks.size()) {
                const size_t old_sz = fn.blocks.size();
                fn.blocks.resize(bb + 1);
                for (size_t i = old_sz; i < fn.blocks.size(); ++i) {
                    fn.blocks[i].id = static_cast<uint32_t>(i);
                }
            }
        };

        auto emit_inst = [&](AirInst inst, bool has_result, bool is_terminator) {
            ensure_bb(cur_bb);
            const uint32_t inst_idx = static_cast<uint32_t>(fn.insts.size());
            if (has_result) {
                const uint32_t vid = next_val_id++;
                inst.result_val = vid;
                AirValue *v = ensure_val_slot(vid);
                v->kind = ValueKind::Instruction;
                v->type_id = inst.type_id;
                v->inst_index = inst_idx;
                if (inst.type_id < mod.types.size() && (mod.types[inst.type_id].kind == TypeKind::Pointer ||
                                                        mod.types[inst.type_id].kind == TypeKind::OpaquePointer)) {
                    v->addrspace = mod.types[inst.type_id].addrspace;
                }
            }
            fn.insts.push_back(std::move(inst));
            fn.blocks[cur_bb].insts.push_back(inst_idx);
            if (is_terminator) {
                ++cur_bb;
            }
        };

        while (br.bit_pos < blk_end) {
            uint64_t id = 0;
            if (!br.read_bits(aw, id)) {
                return false;
            }
            if (id == ABBREV_END_BLOCK) {
                br.align32();
                break;
            }
            if (id == ABBREV_DEFINE_ABBREV) {
                AbbrevDef def;
                if (!read_abbrev_def(def)) {
                    return false;
                }
                abbrevs.push_back(std::move(def));
                continue;
            }
            if (id == ABBREV_ENTER_SUBBLOCK) {
                uint32_t bid = 0, sub_aw = 0, words = 0;
                if (!enter_subblock(bid, sub_aw, words)) {
                    return false;
                }
                const size_t sub_end = br.bit_pos + static_cast<size_t>(words) * 32u;
                if (sub_end > blk_end) {
                    err = "function subblock out of range";
                    return false;
                }
                if (bid == BLK_CONSTANTS) {
                    if (!parse_constants_block(sub_aw, sub_end, fn.local_values)) {
                        return false;
                    }
                    next_val_id = fn.module_val_base + static_cast<uint32_t>(fn.local_values.size());
                } else {
                    br.bit_pos = sub_end;
                }
                br.bit_pos = sub_end;
                continue;
            }

            uint32_t code = 0;
            const uint8_t *blob = nullptr;
            size_t blob_len = 0;
            if (!read_record(static_cast<uint32_t>(id), abbrevs, code, ops, blob, blob_len)) {
                return false;
            }

            size_t oi = 0;
            switch (code) {
            case 1: { // DECLAREBLOCKS
                if (!ops.empty()) {
                    const size_t n = static_cast<size_t>(ops[0]);
                    fn.blocks.resize(n);
                    for (size_t i = 0; i < n; ++i) {
                        fn.blocks[i].id = static_cast<uint32_t>(i);
                    }
                }
                break;
            }
            case 2: { // INST_BINOP
                uint32_t lhs = 0, rhs = 0, ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, lhs, ty) || !decode_val_id(ops, oi, rhs) || oi >= ops.size()) {
                    err = "malformed INST_BINOP";
                    return false;
                }
                const uint32_t raw_op = static_cast<uint32_t>(ops[oi++]);
                const bool is_fp = is_float_type(mod, ty);
                BinOpKind bop = BinOpKind::Add;
                switch (raw_op) {
                case 0:
                    bop = is_fp ? BinOpKind::FAdd : BinOpKind::Add;
                    break;
                case 1:
                    bop = is_fp ? BinOpKind::FSub : BinOpKind::Sub;
                    break;
                case 2:
                    bop = is_fp ? BinOpKind::FMul : BinOpKind::Mul;
                    break;
                case 3:
                    bop = BinOpKind::UDiv;
                    break;
                case 4:
                    bop = is_fp ? BinOpKind::FDiv : BinOpKind::SDiv;
                    break;
                case 5:
                    bop = BinOpKind::URem;
                    break;
                case 6:
                    bop = is_fp ? BinOpKind::FRem : BinOpKind::SRem;
                    break;
                case 7:
                    bop = BinOpKind::Shl;
                    break;
                case 8:
                    bop = BinOpKind::LShr;
                    break;
                case 9:
                    bop = BinOpKind::AShr;
                    break;
                case 10:
                    bop = BinOpKind::And;
                    break;
                case 11:
                    bop = BinOpKind::Or;
                    break;
                case 12:
                    bop = BinOpKind::Xor;
                    break;
                default:
                    bop = BinOpKind::Add;
                    break;
                }
                AirInst inst;
                inst.op = InstOp::BinOp;
                inst.type_id = ty;
                inst.subop = static_cast<uint32_t>(bop);
                if (oi < ops.size()) {
                    inst.fast_math = static_cast<uint32_t>(ops[oi]);
                }
                inst.operands.assign({lhs, rhs});
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 56: { // INST_UNOP (FNeg)
                uint32_t src = 0, ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, src, ty) || oi >= ops.size()) {
                    err = "malformed INST_UNOP";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::UnOp;
                inst.type_id = ty;
                inst.subop = static_cast<uint32_t>(ops[oi++]);
                if (oi < ops.size()) {
                    inst.fast_math = static_cast<uint32_t>(ops[oi]);
                }
                inst.operands.assign({src});
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 3: { // INST_CAST
                uint32_t src = 0, src_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, src, src_ty) || oi + 1 >= ops.size()) {
                    err = "malformed INST_CAST";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::Cast;
                inst.type_id = static_cast<uint32_t>(ops[oi++]);
                inst.subop = static_cast<uint32_t>(ops[oi++]);
                inst.operands.assign({src});
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 4:  // INST_GEP_OLD
            case 30: // INST_INBOUNDS_GEP_OLD
            case 43: // INST_GEP
            {
                AirInst inst;
                inst.op = InstOp::Gep;
                uint32_t explicit_ty = kInvalidId;
                if (code == 43) {
                    if (ops.size() < 3) {
                        err = "malformed INST_GEP";
                        return false;
                    }
                    inst.is_inbounds = (ops[oi++] != 0);
                    explicit_ty = static_cast<uint32_t>(ops[oi++]);
                } else {
                    inst.is_inbounds = (code == 30);
                }
                uint32_t base_ptr = 0, ptr_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, base_ptr, ptr_ty)) {
                    err = "malformed INST_GEP base pointer";
                    return false;
                }
                if (explicit_ty == kInvalidId) {
                    explicit_ty = infer_pointee_type(base_ptr, fn);
                }
                inst.explicit_type_id = explicit_ty;
                inst.operands.push_back(base_ptr);
                std::vector<uint32_t> idx_vals;
                while (oi < ops.size()) {
                    uint32_t idx_v = 0, idx_t = kInvalidId;
                    if (!decode_val_type_pair(ops, oi, idx_v, idx_t)) {
                        return false;
                    }
                    inst.operands.push_back(idx_v);
                    idx_vals.push_back(idx_v);
                }
                const uint32_t aspace = infer_ptr_addrspace(base_ptr, fn);
                inst.type_id = infer_gep_result_type(explicit_ty, aspace, idx_vals, fn);
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 5:  // INST_SELECT
            case 29: // INST_VSELECT
            {
                uint32_t tval = 0, fval = 0, cond = 0, ty = kInvalidId, cond_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, tval, ty) || !decode_val_id(ops, oi, fval)) {
                    err = "malformed INST_SELECT";
                    return false;
                }
                if (code == 29) {
                    if (!decode_val_type_pair(ops, oi, cond, cond_ty)) {
                        return false;
                    }
                } else {
                    if (!decode_val_id(ops, oi, cond)) {
                        return false;
                    }
                }
                AirInst inst;
                inst.op = InstOp::Select;
                inst.type_id = ty;
                inst.operands.assign({cond, tval, fval});
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 6: { // INST_EXTRACTELT
                uint32_t vec = 0, vec_ty = kInvalidId, idx = 0, idx_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, vec, vec_ty) || !decode_val_type_pair(ops, oi, idx, idx_ty)) {
                    err = "malformed INST_EXTRACTELT";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::ExtractElt;
                inst.type_id = (vec_ty < mod.types.size()) ? mod.types[vec_ty].elem_type : kInvalidId;
                inst.operands.assign({vec, idx});
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 7: { // INST_INSERTELT
                uint32_t vec = 0, vec_ty = kInvalidId, elt = 0, idx = 0, idx_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, vec, vec_ty) ||
                    !decode_val_id(ops, oi, elt) ||
                    !decode_val_type_pair(ops, oi, idx, idx_ty)) {
                    err = "malformed INST_INSERTELT";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::InsertElt;
                inst.type_id = vec_ty;
                inst.operands.assign({vec, elt, idx});
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 8: { // INST_SHUFFLEVEC
                uint32_t v1 = 0, v1_ty = kInvalidId, v2 = 0, mask = 0, mask_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, v1, v1_ty) ||
                    !decode_val_id(ops, oi, v2) ||
                    !decode_val_type_pair(ops, oi, mask, mask_ty)) {
                    err = "malformed INST_SHUFFLEVEC";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::ShuffleVec;
                inst.operands.assign({v1, v2, mask});
                uint32_t elem_ty = (v1_ty < mod.types.size()) ? mod.types[v1_ty].elem_type : kInvalidId;
                uint64_t out_n = (mask_ty < mod.types.size()) ? mod.types[mask_ty].num_elems : 1;
                // Find or synthesize output vector type <out_n x elem_ty>.
                uint32_t res_ty = kInvalidId;
                for (uint32_t ti = 0; ti < mod.types.size(); ++ti) {
                    if (mod.types[ti].kind == TypeKind::Vector &&
                        mod.types[ti].elem_type == elem_ty &&
                        mod.types[ti].num_elems == out_n) {
                        res_ty = ti;
                        break;
                    }
                }
                if (res_ty == kInvalidId) {
                    AirType vt;
                    vt.kind = TypeKind::Vector;
                    vt.elem_type = elem_ty;
                    vt.num_elems = out_n;
                    mod.types.push_back(vt);
                    res_ty = static_cast<uint32_t>(mod.types.size() - 1);
                }
                inst.type_id = res_ty;
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 9:  // INST_CMP
            case 28: // INST_CMP2
            {
                uint32_t lhs = 0, rhs = 0, ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, lhs, ty) || !decode_val_id(ops, oi, rhs) || oi >= ops.size()) {
                    err = "malformed INST_CMP";
                    return false;
                }
                const uint32_t pred = static_cast<uint32_t>(ops[oi++]);
                AirInst inst;
                inst.op = InstOp::Cmp;
                inst.subop = pred;
                inst.is_fcmp = (pred < 16u);
                if (oi < ops.size()) {
                    inst.fast_math = static_cast<uint32_t>(ops[oi]);
                }
                inst.operands.assign({lhs, rhs});
                // Result is i1 or <N x i1>.
                uint32_t i1_ty = kInvalidId;
                for (uint32_t ti = 0; ti < mod.types.size(); ++ti) {
                    if (mod.types[ti].kind == TypeKind::Integer && mod.types[ti].bit_width == 1) {
                        i1_ty = ti;
                        break;
                    }
                }
                if (i1_ty == kInvalidId) {
                    AirType t;
                    t.kind = TypeKind::Integer;
                    t.bit_width = 1;
                    mod.types.push_back(t);
                    i1_ty = static_cast<uint32_t>(mod.types.size() - 1);
                }
                if (ty < mod.types.size() && mod.types[ty].kind == TypeKind::Vector) {
                    AirType vt;
                    vt.kind = TypeKind::Vector;
                    vt.elem_type = i1_ty;
                    vt.num_elems = mod.types[ty].num_elems;
                    mod.types.push_back(vt);
                    inst.type_id = static_cast<uint32_t>(mod.types.size() - 1);
                } else {
                    inst.type_id = i1_ty;
                }
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 10: { // INST_RET
                AirInst inst;
                inst.op = InstOp::Ret;
                if (!ops.empty()) {
                    uint32_t rv = 0, rt = kInvalidId;
                    if (!decode_val_type_pair(ops, oi, rv, rt)) {
                        return false;
                    }
                    inst.operands.push_back(rv);
                    inst.type_id = rt;
                }
                emit_inst(std::move(inst), false, true);
                break;
            }
            case 11: { // INST_BR
                AirInst inst;
                inst.op = InstOp::Br;
                if (ops.size() == 1) {
                    inst.true_bb = static_cast<uint32_t>(ops[0]);
                } else if (ops.size() >= 3) {
                    inst.true_bb = static_cast<uint32_t>(ops[0]);
                    inst.false_bb = static_cast<uint32_t>(ops[1]);
                    oi = 2;
                    uint32_t cond = 0;
                    if (!decode_val_id(ops, oi, cond)) {
                        return false;
                    }
                    inst.operands.push_back(cond);
                }
                emit_inst(std::move(inst), false, true);
                break;
            }
            case 12: { // INST_SWITCH
                if (ops.size() < 3) {
                    err = "malformed INST_SWITCH";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::Switch;
                oi = 1; // ops[0] is condition type
                uint32_t cond = 0;
                if (!decode_val_id(ops, oi, cond)) {
                    return false;
                }
                inst.operands.push_back(cond);
                inst.switch_default_bb = static_cast<uint32_t>(ops[oi++]);
                // Classic encoding: pairs of (const_val_id, dest_bb).
                while (oi + 1 < ops.size()) {
                    const uint32_t val_id = static_cast<uint32_t>(ops[oi++]);
                    const uint32_t dest_bb = static_cast<uint32_t>(ops[oi++]);
                    const AirValue *cv = get_value(mod, &fn, val_id);
                    const uint64_t cval = (cv && cv->kind == ValueKind::ConstInt) ? cv->int_val : 0ULL;
                    inst.switch_vals.push_back(cval);
                    inst.switch_bbs.push_back(dest_bb);
                }
                emit_inst(std::move(inst), false, true);
                break;
            }
            case 15: { // INST_UNREACHABLE
                AirInst inst;
                inst.op = InstOp::Unreachable;
                emit_inst(std::move(inst), false, true);
                break;
            }
            case 16: { // INST_PHI
                if (ops.empty()) {
                    err = "malformed INST_PHI";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::Phi;
                inst.type_id = static_cast<uint32_t>(ops[0]);
                for (size_t i = 1; i + 1 < ops.size(); i += 2) {
                    const int64_t delta = static_cast<int64_t>(decode_svbr(ops[i]));
                    const uint32_t vid = static_cast<uint32_t>(static_cast<int64_t>(next_val_id) - delta);
                    const uint32_t bb = static_cast<uint32_t>(ops[i + 1]);
                    if (vid >= next_val_id) {
                        AirValue *fv = ensure_val_slot(vid);
                        fv->type_id = inst.type_id;
                    }
                    inst.operands.push_back(vid);
                    inst.phi_bbs.push_back(bb);
                }
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 19: { // INST_ALLOCA
                if (ops.size() < 4) {
                    err = "malformed INST_ALLOCA";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::Alloca;
                const uint32_t raw_ty = static_cast<uint32_t>(ops[0]);
                const uint64_t align_flags = ops[3];
                const bool explicit_ty = (align_flags & (1ULL << 6)) != 0;
                uint32_t elem_ty = raw_ty;
                if (!explicit_ty && raw_ty < mod.types.size() && mod.types[raw_ty].kind == TypeKind::Pointer) {
                    elem_ty = mod.types[raw_ty].elem_type;
                }
                inst.explicit_type_id = elem_ty;
                inst.type_id = ensure_pointer_type(elem_ty, 0);
                // ops[2] is absolute value ID of array size in ALLOCA.
                inst.operands.push_back(static_cast<uint32_t>(ops[2]));
                const uint32_t align_enc = static_cast<uint32_t>(align_flags & 0x1Fu);
                inst.align = (align_enc > 0 && align_enc <= 31u) ? (1u << (align_enc - 1u)) : 0u;
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 20: // INST_LOAD
            case kInstLoadAtomic: {
                uint32_t ptr = 0, ptr_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, ptr, ptr_ty)) {
                    err = "malformed INST_LOAD";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::Load;
                inst.operands.assign({ptr});
                const size_t rem = ops.size() - oi;
                const size_t expected_no_ty = (code == kInstLoadAtomic) ? 4u : 2u;
                if (rem > expected_no_ty) {
                    inst.type_id = static_cast<uint32_t>(ops[oi++]);
                } else {
                    inst.type_id = infer_pointee_type(ptr, fn);
                }
                if (oi < ops.size()) {
                    const uint32_t a = static_cast<uint32_t>(ops[oi++]);
                    inst.align = (a > 0 && a <= 31u) ? (1u << (a - 1u)) : 0u;
                }
                if (oi < ops.size()) {
                    inst.is_volatile = (ops[oi++] != 0);
                }
                if (code == kInstLoadAtomic && oi < ops.size()) {
                    inst.atomic_ordering = static_cast<uint32_t>(ops[oi++]);
                }
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 24: // INST_STORE_OLD
            case 44: // INST_STORE
            case kInstStoreAtomicOld:
            case kInstStoreAtomic: {
                uint32_t ptr = 0, ptr_ty = kInvalidId, val = 0, val_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, ptr, ptr_ty)) {
                    err = "malformed INST_STORE ptr";
                    return false;
                }
                if (code == 44 || code == kInstStoreAtomic) {
                    if (!decode_val_type_pair(ops, oi, val, val_ty)) {
                        err = "malformed INST_STORE val";
                        return false;
                    }
                } else {
                    if (!decode_val_id(ops, oi, val)) {
                        return false;
                    }
                }
                AirInst inst;
                inst.op = InstOp::Store;
                inst.operands.assign({ptr, val});
                if (oi < ops.size()) {
                    const uint32_t a = static_cast<uint32_t>(ops[oi++]);
                    inst.align = (a > 0 && a <= 31u) ? (1u << (a - 1u)) : 0u;
                }
                if (oi < ops.size()) {
                    inst.is_volatile = (ops[oi++] != 0);
                }
                if ((code == kInstStoreAtomicOld || code == kInstStoreAtomic) && oi < ops.size()) {
                    inst.atomic_ordering = static_cast<uint32_t>(ops[oi++]);
                }
                emit_inst(std::move(inst), false, false);
                break;
            }
            case 26: { // INST_EXTRACTVAL
                uint32_t agg = 0, agg_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, agg, agg_ty)) {
                    err = "malformed INST_EXTRACTVAL";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::ExtractVal;
                inst.operands.assign({agg});
                uint32_t cur = agg_ty;
                while (oi < ops.size()) {
                    const uint32_t idx = static_cast<uint32_t>(ops[oi++]);
                    inst.indices.push_back(idx);
                    if (cur < mod.types.size()) {
                        const AirType &t = mod.types[cur];
                        if (t.kind == TypeKind::Struct && idx < t.fields.size()) {
                            cur = t.fields[idx];
                        } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                            cur = t.elem_type;
                        }
                    }
                }
                inst.type_id = cur;
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 27: { // INST_INSERTVAL
                uint32_t agg = 0, agg_ty = kInvalidId, val = 0, val_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, agg, agg_ty) || !decode_val_type_pair(ops, oi, val, val_ty)) {
                    err = "malformed INST_INSERTVAL";
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::InsertVal;
                inst.type_id = agg_ty;
                inst.operands.assign({agg, val});
                while (oi < ops.size()) {
                    inst.indices.push_back(static_cast<uint32_t>(ops[oi++]));
                }
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 34: { // INST_CALL
                if (ops.size() < 3) {
                    err = "malformed INST_CALL";
                    return false;
                }
                const uint32_t call_param_attr = static_cast<uint32_t>(ops[0]);
                oi = 1;
                const uint64_t cc_flags = ops[oi++];
                uint32_t fmf = 0;
                if ((cc_flags & (1ULL << 17)) != 0 && oi < ops.size()) {
                    fmf = static_cast<uint32_t>(ops[oi++]);
                }
                uint32_t fn_ty = kInvalidId;
                if ((cc_flags & (1ULL << 15)) != 0 && oi < ops.size()) {
                    fn_ty = static_cast<uint32_t>(ops[oi++]);
                }
                uint32_t callee = 0, callee_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, callee, callee_ty)) {
                    err = "malformed INST_CALL callee";
                    return false;
                }
                if (fn_ty == kInvalidId) {
                    const AirValue *cv = get_value(mod, &fn, callee);
                    if (cv && cv->kind == ValueKind::Function && cv->func_index < mod.functions.size()) {
                        fn_ty = mod.functions[cv->func_index].func_type_id;
                    } else if (callee_ty < mod.types.size() && mod.types[callee_ty].kind == TypeKind::Pointer) {
                        fn_ty = mod.types[callee_ty].elem_type;
                    } else {
                        fn_ty = callee_ty;
                    }
                }
                AirInst inst;
                inst.op = InstOp::Call;
                inst.explicit_type_id = fn_ty;
                inst.param_attr_id = call_param_attr;
                inst.fast_math = fmf;
                inst.operands.push_back(callee);
                size_t param_idx = 0;
                const AirType *ft = (fn_ty < mod.types.size() && mod.types[fn_ty].kind == TypeKind::Function)
                                        ? &mod.types[fn_ty]
                                        : nullptr;
                while (oi < ops.size()) {
                    uint32_t arg_v = 0;
                    uint32_t arg_t = kInvalidId;
                    const bool is_vararg_extra = ft && ft->is_vararg && param_idx >= ft->fields.size();
                    const bool is_md_param = ft &&
                                             param_idx < ft->fields.size() &&
                                             ft->fields[param_idx] < mod.types.size() &&
                                             mod.types[ft->fields[param_idx]].kind == TypeKind::Metadata;
                    if (is_md_param) {
                        // Metadata argument carries a direct metadata ID, skip value decode.
                        ++oi;
                        inst.operands.push_back(kInvalidId);
                    } else if (is_vararg_extra) {
                        if (!decode_val_type_pair(ops, oi, arg_v, arg_t)) {
                            break;
                        }
                        inst.operands.push_back(arg_v);
                    } else {
                        if (!decode_val_id(ops, oi, arg_v)) {
                            break;
                        }
                        inst.operands.push_back(arg_v);
                    }
                    ++param_idx;
                }
                const uint32_t ret_ty = ft ? ft->ret_type : kInvalidId;
                inst.type_id = ret_ty;
                const bool has_res = (ret_ty < mod.types.size()) && (mod.types[ret_ty].kind != TypeKind::Void);
                emit_inst(std::move(inst), has_res, false);
                break;
            }
            case 36: { // INST_FENCE
                AirInst inst;
                inst.op = InstOp::Fence;
                if (!ops.empty()) {
                    inst.atomic_ordering = static_cast<uint32_t>(ops[0]);
                }
                emit_inst(std::move(inst), false, false);
                break;
            }
            case 38: // INST_ATOMICRMW_OLD
            case kInstAtomicRmw: {
                uint32_t ptr = 0, ptr_ty = kInvalidId, val = 0, val_ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, ptr, ptr_ty)) {
                    return false;
                }
                if (code == kInstAtomicRmw) {
                    if (!decode_val_type_pair(ops, oi, val, val_ty)) {
                        return false;
                    }
                } else {
                    if (!decode_val_id(ops, oi, val)) {
                        return false;
                    }
                    val_ty = infer_pointee_type(ptr, fn);
                }
                AirInst inst;
                inst.op = InstOp::AtomicRmw;
                inst.type_id = val_ty;
                inst.operands.assign({ptr, val});
                if (oi < ops.size()) {
                    inst.subop = static_cast<uint32_t>(ops[oi++]);
                }
                if (oi < ops.size()) {
                    inst.is_volatile = (ops[oi++] != 0);
                }
                if (oi < ops.size()) {
                    inst.atomic_ordering = static_cast<uint32_t>(ops[oi++]);
                }
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 37: // INST_CMPXCHG_OLD
            case 46: // INST_CMPXCHG
            {
                uint32_t ptr = 0, ptr_ty = kInvalidId, cmp = 0, cmp_ty = kInvalidId, newv = 0;
                if (!decode_val_type_pair(ops, oi, ptr, ptr_ty)) {
                    return false;
                }
                if (code == 46) {
                    if (!decode_val_type_pair(ops, oi, cmp, cmp_ty) || !decode_val_id(ops, oi, newv)) {
                        return false;
                    }
                } else {
                    if (!decode_val_id(ops, oi, cmp) || !decode_val_id(ops, oi, newv)) {
                        return false;
                    }
                    cmp_ty = infer_pointee_type(ptr, fn);
                }
                AirInst inst;
                inst.op = InstOp::CmpXchg;
                inst.operands.assign({ptr, cmp, newv});
                if (oi < ops.size()) {
                    inst.is_volatile = (ops[oi++] != 0);
                }
                if (oi < ops.size()) {
                    inst.atomic_ordering = static_cast<uint32_t>(ops[oi++]);
                }
                // Returns { T, i1 }.
                uint32_t i1_ty = kInvalidId;
                for (uint32_t ti = 0; ti < mod.types.size(); ++ti) {
                    if (mod.types[ti].kind == TypeKind::Integer && mod.types[ti].bit_width == 1) {
                        i1_ty = ti;
                        break;
                    }
                }
                if (i1_ty == kInvalidId) {
                    AirType t;
                    t.kind = TypeKind::Integer;
                    t.bit_width = 1;
                    mod.types.push_back(t);
                    i1_ty = static_cast<uint32_t>(mod.types.size() - 1);
                }
                AirType st;
                st.kind = TypeKind::Struct;
                st.fields.assign({cmp_ty, i1_ty});
                mod.types.push_back(st);
                inst.type_id = static_cast<uint32_t>(mod.types.size() - 1);
                emit_inst(std::move(inst), true, false);
                break;
            }
            case 58: { // INST_FREEZE
                uint32_t src = 0, ty = kInvalidId;
                if (!decode_val_type_pair(ops, oi, src, ty)) {
                    return false;
                }
                AirInst inst;
                inst.op = InstOp::Freeze;
                inst.type_id = ty;
                inst.operands.assign({src});
                emit_inst(std::move(inst), true, false);
                break;
            }
            default:
                // Debug/location/operand-bundle auxiliary records produce no SSA value.
                break;
            }
        }

        // Build CFG predecessor/successor edges.
        for (uint32_t bi = 0; bi < fn.blocks.size(); ++bi) {
            auto &bb = fn.blocks[bi];
            if (bb.insts.empty()) {
                continue;
            }
            const AirInst &term = fn.insts[bb.insts.back()];
            auto add_edge = [&](uint32_t dst) {
                if (dst >= fn.blocks.size()) {
                    return;
                }
                if (std::find(bb.succs.begin(), bb.succs.end(), dst) == bb.succs.end()) {
                    bb.succs.push_back(dst);
                }
                auto &preds = fn.blocks[dst].preds;
                if (std::find(preds.begin(), preds.end(), bi) == preds.end()) {
                    preds.push_back(bi);
                }
            };
            if (term.op == InstOp::Br) {
                if (term.true_bb != kInvalidId) {
                    add_edge(term.true_bb);
                }
                if (term.false_bb != kInvalidId) {
                    add_edge(term.false_bb);
                }
            } else if (term.op == InstOp::Switch) {
                if (term.switch_default_bb != kInvalidId) {
                    add_edge(term.switch_default_bb);
                }
                for (uint32_t dst : term.switch_bbs) {
                    add_edge(dst);
                }
            }
        }
        return true;
    }

    bool parse_paramattr_group_block(uint32_t aw, size_t blk_end) {
        std::vector<AbbrevDef> abbrevs = blockinfo_abbrevs[BLK_PARAMATTR_GROUP];
        std::vector<uint64_t> ops;
        while (br.bit_pos < blk_end) {
            uint64_t id = 0;
            if (!br.read_bits(aw, id)) {
                return false;
            }
            if (id == ABBREV_END_BLOCK) {
                return br.align32();
            }
            if (id == ABBREV_DEFINE_ABBREV) {
                AbbrevDef def;
                if (!read_abbrev_def(def)) {
                    return false;
                }
                abbrevs.push_back(std::move(def));
                continue;
            }
            if (id == ABBREV_ENTER_SUBBLOCK) {
                uint32_t bid = 0, sub_aw = 0, words = 0;
                if (!enter_subblock(bid, sub_aw, words) || !br.skip_words(words)) {
                    return false;
                }
                continue;
            }
            uint32_t code = 0;
            const uint8_t *blob = nullptr;
            size_t blob_len = 0;
            if (!read_record(static_cast<uint32_t>(id), abbrevs, code, ops, blob, blob_len)) {
                return false;
            }
            if (code != 3 || ops.size() < 2) {
                continue;
            }
            AirParamAttrGroup grp;
            grp.group_id = static_cast<uint32_t>(ops[0]);
            grp.param_index = static_cast<uint32_t>(ops[1]);
            size_t i = 2;
            while (i < ops.size()) {
                const uint64_t tag = ops[i++];
                if (tag == 0) {
                    if (i >= ops.size()) {
                        break;
                    }
                    const uint64_t kind = ops[i++];
                    if (kind == kAttrByVal) {
                        grp.attr.is_byval = true;
                    } else if (kind == 9) {
                        grp.attr.is_noalias = true;
                    } else if (kind == 10) {
                        grp.attr.is_nocapture = true;
                    } else if (kind == 20) {
                        grp.attr.is_readnone = true;
                        grp.attr.is_readonly = true;
                    } else if (kind == 21) {
                        grp.attr.is_readonly = true;
                    } else if (kind == 52) {
                        grp.attr.is_writeonly = true;
                    }
                } else if (tag == 1) {
                    if (i + 1 >= ops.size()) {
                        break;
                    }
                    const uint64_t kind = ops[i++];
                    const uint64_t val = ops[i++];
                    if (kind == 1) {
                        if (val > 0ULL && (val & (val - 1ULL)) == 0ULL) {
                            grp.attr.align = static_cast<uint32_t>(std::min<uint64_t>(val, 64ULL));
                        }
                    } else if (kind == 41) {
                        grp.attr.deref_bytes = val;
                    } else if (kind == 86) {
                        // LLVM ATTR_KIND_MEMORY: 2-bit ModRef (bit 0 = Read, bit 1 = Write) per location.
                        if (val == 0ULL) {
                            grp.attr.is_readnone = true;
                            grp.attr.is_readonly = true;
                        } else if ((val & 0xAAAAAAAAAAAAAAAAULL) == 0ULL) {
                            grp.attr.is_readonly = true;
                        } else if ((val & 0x5555555555555555ULL) == 0ULL) {
                            grp.attr.is_writeonly = true;
                        }
                    }
                } else if (tag == 3 || tag == 4) {
                    const size_t name = i;
                    while (i < ops.size() && ops[i] != 0)
                        ++i;
                    if (i == ops.size())
                        return false;
                    constexpr char shape[] = "work-group-size";
                    const bool required = grp.param_index == kInvalidId &&
                                          i - name == sizeof(shape) - 1 &&
                                          std::equal(ops.begin() + name, ops.begin() + i, shape);
                    ++i;
                    if (required) {
                        if (tag == 3 || grp.workgroup_size[0])
                            return false;
                        for (unsigned axis = 0; axis < 3; ++axis) {
                            uint32_t n = 0;
                            while (i < ops.size() && ops[i] >= '0' && ops[i] <= '9') {
                                n = n * 10 + static_cast<uint32_t>(ops[i++] - '0');
                                if (n > NVAIR_MAX_WORKGROUP_THREADS)
                                    return false;
                            }
                            if (!n || i == ops.size() || ops[i++] != (axis == 2 ? 0u : ','))
                                return false;
                            grp.workgroup_size[axis] = static_cast<uint16_t>(n);
                        }
                        const auto &size = grp.workgroup_size;
                        if (!nvair_workgroup_threads(size[0], size[1], size[2]))
                            return false;
                    } else if (tag == 4) {
                        while (i < ops.size() && ops[i] != 0)
                            ++i;
                        if (i == ops.size())
                            return false;
                        ++i;
                    }
                } else if (tag == 5) {
                    if (i >= ops.size()) {
                        break;
                    }
                    grp.attr.is_byval |= ops[i++] == kAttrByVal;
                } else if (tag == 6) {
                    if (i + 1 >= ops.size()) {
                        break;
                    }
                    if (ops[i] == kAttrByVal) {
                        if (ops[i + 1] >= kInvalidId)
                            return false;
                        grp.attr.is_byval = true;
                        grp.attr.byval_type = static_cast<uint32_t>(ops[i + 1]);
                    }
                    i += 2;
                } else if (tag == 7) {
                    if (i + 1 >= ops.size()) {
                        break;
                    }
                    ++i;
                    const uint64_t bitwidth = ops[i++];
                    const uint64_t words = (bitwidth + 63ULL) / 64ULL;
                    if (words > 16ULL || i + 2ULL * words > ops.size()) {
                        break;
                    }
                    i += static_cast<size_t>(2ULL * words);
                } else if (tag == 8) {
                    if (i + 2 >= ops.size()) {
                        break;
                    }
                    ++i;
                    const uint64_t num_ranges = ops[i++];
                    const uint64_t bitwidth = ops[i++];
                    const uint64_t words = (bitwidth + 63ULL) / 64ULL;
                    if (num_ranges > 64ULL || words > 16ULL || i + 2ULL * num_ranges * words > ops.size()) {
                        break;
                    }
                    i += static_cast<size_t>(2ULL * num_ranges * words);
                } else {
                    break;
                }
            }
            mod.param_attr_groups[grp.group_id] = grp;
        }
        return true;
    }

    bool parse_paramattr_block(uint32_t aw, size_t blk_end) {
        std::vector<AbbrevDef> abbrevs = blockinfo_abbrevs[BLK_PARAMATTR];
        std::vector<uint64_t> ops;
        uint32_t synth_grp_id = 0x80000000u;
        while (br.bit_pos < blk_end) {
            uint64_t id = 0;
            if (!br.read_bits(aw, id)) {
                return false;
            }
            if (id == ABBREV_END_BLOCK) {
                return br.align32();
            }
            if (id == ABBREV_DEFINE_ABBREV) {
                AbbrevDef def;
                if (!read_abbrev_def(def)) {
                    return false;
                }
                abbrevs.push_back(std::move(def));
                continue;
            }
            if (id == ABBREV_ENTER_SUBBLOCK) {
                uint32_t bid = 0, sub_aw = 0, words = 0;
                if (!enter_subblock(bid, sub_aw, words) || !br.skip_words(words)) {
                    return false;
                }
                continue;
            }
            uint32_t code = 0;
            const uint8_t *blob = nullptr;
            size_t blob_len = 0;
            if (!read_record(static_cast<uint32_t>(id), abbrevs, code, ops, blob, blob_len)) {
                return false;
            }
            if (code == 2) {
                std::vector<uint32_t> grp_ids;
                grp_ids.reserve(ops.size());
                for (uint64_t v : ops) {
                    grp_ids.push_back(static_cast<uint32_t>(v));
                }
                mod.param_attr_lists.push_back(std::move(grp_ids));
            } else if (code == 1) {
                std::vector<uint32_t> grp_ids;
                for (size_t i = 0; i + 1 < ops.size(); i += 2) {
                    AirParamAttrGroup grp;
                    grp.group_id = synth_grp_id++;
                    grp.param_index = static_cast<uint32_t>(ops[i]);
                    const uint64_t bits = ops[i + 1];
                    if ((bits & (1ULL << 6)) != 0) {
                        grp.attr.is_noalias = true;
                    }
                    if ((bits & (1ULL << 10)) != 0) {
                        grp.attr.is_readnone = true;
                        grp.attr.is_readonly = true;
                    }
                    if ((bits & (1ULL << 11)) != 0) {
                        grp.attr.is_readonly = true;
                    }
                    const uint32_t aexp = static_cast<uint32_t>((bits >> 16) & 0x1Fu);
                    if (aexp > 0u && aexp <= 7u) {
                        grp.attr.align = 1u << (aexp - 1u);
                    }
                    mod.param_attr_groups[grp.group_id] = grp;
                    grp_ids.push_back(grp.group_id);
                }
                mod.param_attr_lists.push_back(std::move(grp_ids));
            }
        }
        return true;
    }

    bool parse_module_block(uint32_t aw, size_t blk_end) {
        std::vector<AbbrevDef> abbrevs = blockinfo_abbrevs[BLK_MODULE];
        std::vector<uint64_t> ops;

        while (br.bit_pos < blk_end) {
            uint64_t id = 0;
            if (!br.read_bits(aw, id)) {
                return false;
            }
            if (id == ABBREV_END_BLOCK) {
                return br.align32();
            }
            if (id == ABBREV_DEFINE_ABBREV) {
                AbbrevDef def;
                if (!read_abbrev_def(def)) {
                    return false;
                }
                abbrevs.push_back(std::move(def));
                continue;
            }
            if (id == ABBREV_ENTER_SUBBLOCK) {
                uint32_t bid = 0, sub_aw = 0, words = 0;
                if (!enter_subblock(bid, sub_aw, words)) {
                    return false;
                }
                const size_t sub_end = br.bit_pos + static_cast<size_t>(words) * 32u;
                if (sub_end > blk_end) {
                    err = "module subblock length out of range";
                    return false;
                }
                bool ok = true;
                if (bid == BLK_BLOCKINFO) {
                    ok = parse_blockinfo(sub_aw, sub_end);
                } else if (bid == BLK_PARAMATTR_GROUP) {
                    ok = parse_paramattr_group_block(sub_aw, sub_end);
                } else if (bid == BLK_PARAMATTR) {
                    ok = parse_paramattr_block(sub_aw, sub_end);
                } else if (bid == BLK_TYPE_NEW) {
                    ok = parse_type_block(sub_aw, sub_end);
                } else if (bid == BLK_CONSTANTS) {
                    ok = parse_constants_block(sub_aw, sub_end, mod.values);
                } else if (bid == BLK_METADATA) {
                    ok = parse_metadata_block(sub_aw, sub_end, true);
                } else if (bid == BLK_VALUE_SYMTAB) {
                    ok = parse_value_symtab(sub_aw, sub_end);
                } else if (bid == BLK_FUNCTION) {
                    ok = parse_function_block(sub_aw, sub_end);
                }
                if (!ok) {
                    return false;
                }
                br.bit_pos = sub_end;
                continue;
            }

            uint32_t code = 0;
            const uint8_t *blob = nullptr;
            size_t blob_len = 0;
            if (!read_record(static_cast<uint32_t>(id), abbrevs, code, ops, blob, blob_len)) {
                return false;
            }

            switch (code) {
            case 1: // VERSION
                if (!ops.empty()) {
                    module_version = static_cast<uint32_t>(ops[0]);
                }
                break;
            case 2: // TRIPLE
                mod.target_triple = ops_to_string(ops);
                break;
            case 3: // DATALAYOUT
                mod.data_layout = ops_to_string(ops);
                break;
            case 7: { // GLOBALVAR
                size_t oi = 0;
                std::string name;
                if (module_version >= 2 && ops.size() >= 2) {
                    const size_t off = static_cast<size_t>(ops[oi++]);
                    const size_t len = static_cast<size_t>(ops[oi++]);
                    if (off <= strtab.size() && len <= strtab.size() - off) {
                        name = strtab.substr(off, len);
                    }
                }
                AirValue gv;
                gv.kind = ValueKind::GlobalVar;
                gv.name = std::move(name);
                if (oi + 1 < ops.size()) {
                    const uint32_t raw_ty = static_cast<uint32_t>(ops[oi++]);
                    const uint64_t flags = ops[oi++];
                    gv.is_constant_global = (flags & 1ULL) != 0;
                    const bool explicit_ty = (flags & 2ULL) != 0;
                    gv.addrspace = static_cast<uint32_t>(flags >> 2);
                    if (explicit_ty) {
                        gv.global_elem_type = raw_ty;
                        gv.type_id = ensure_pointer_type(raw_ty, gv.addrspace);
                    } else {
                        gv.type_id = raw_ty;
                        if (raw_ty < mod.types.size() && mod.types[raw_ty].kind == TypeKind::Pointer) {
                            gv.global_elem_type = mod.types[raw_ty].elem_type;
                            gv.addrspace = mod.types[raw_ty].addrspace;
                        }
                    }
                    if (oi < ops.size()) {
                        if (ops[oi] != 0) {
                            gv.global_init_val = static_cast<uint32_t>(ops[oi] - 1);
                        }
                        ++oi;
                    }
                    if (oi < ops.size()) {
                        ++oi; // linkage
                    }
                    if (oi < ops.size()) {
                        const auto a = ops[oi++];
                        if (a > std::numeric_limits<uint32_t>::digits) {
                            err = "Global alignment out of range";
                            return false;
                        }
                        gv.align = a ? 1u << (a - 1u) : 0u;
                    }
                }
                mod.values.push_back(std::move(gv));
                break;
            }
            case 8: { // FUNCTION
                size_t oi = 0;
                std::string name;
                if (module_version >= 2 && ops.size() >= 2) {
                    const size_t off = static_cast<size_t>(ops[oi++]);
                    const size_t len = static_cast<size_t>(ops[oi++]);
                    if (off <= strtab.size() && len <= strtab.size() - off) {
                        name = strtab.substr(off, len);
                    }
                }
                const uint32_t raw_ty = (oi < ops.size()) ? static_cast<uint32_t>(ops[oi++]) : kInvalidId;
                if (oi < ops.size()) {
                    ++oi; // calling convention
                }
                const bool is_proto = (oi < ops.size()) ? (ops[oi++] != 0) : true;
                if (oi < ops.size()) {
                    ++oi; // linkage
                }
                const uint32_t param_attr_id = (oi < ops.size()) ? static_cast<uint32_t>(ops[oi++]) : 0u;

                uint32_t fn_ty = raw_ty;
                uint32_t ptr_ty = raw_ty;
                if (raw_ty < mod.types.size()) {
                    if (mod.types[raw_ty].kind == TypeKind::Pointer) {
                        fn_ty = mod.types[raw_ty].elem_type;
                    } else {
                        ptr_ty = ensure_pointer_type(fn_ty, 0);
                    }
                }

                const uint32_t fn_idx = static_cast<uint32_t>(mod.functions.size());
                const uint32_t val_id = static_cast<uint32_t>(mod.values.size());

                AirFunction f;
                f.val_id = val_id;
                f.func_type_id = fn_ty;
                f.param_attr_id = param_attr_id;
                f.name = name;
                f.is_declaration = is_proto;
                mod.functions.push_back(std::move(f));

                AirValue fv;
                fv.kind = ValueKind::Function;
                fv.type_id = ptr_ty;
                fv.name = std::move(name);
                fv.func_index = fn_idx;
                mod.values.push_back(std::move(fv));
                break;
            }
            case 9:  // ALIAS_OLD
            case 14: // ALIAS
            case 15: // IFUNC
            {
                AirValue av;
                av.kind = ValueKind::Unknown;
                mod.values.push_back(std::move(av));
                break;
            }
            case 16: // SOURCE_FILENAME
                mod.source_filename = ops_to_string(ops);
                break;
            default:
                break;
            }
        }
        return true;
    }

    bool parse() {
        if (!prescan_strtab()) {
            return false;
        }
        bool found_module = false;
        while (!br.eof()) {
            uint64_t id = 0;
            if (!br.read_bits(2, id)) {
                break;
            }
            if (id != ABBREV_ENTER_SUBBLOCK) {
                break;
            }
            uint32_t bid = 0, aw = 0, words = 0;
            if (!enter_subblock(bid, aw, words)) {
                return false;
            }
            const size_t blk_end = br.bit_pos + static_cast<size_t>(words) * 32u;
            if (blk_end > br.total_bits()) {
                err = "top-level block truncated";
                return false;
            }
            if (bid == BLK_MODULE) {
                found_module = true;
                if (!parse_module_block(aw, blk_end)) {
                    return false;
                }
            }
            br.bit_pos = blk_end;
        }
        if (!found_module) {
            err = "bitcode stream contains no MODULE_BLOCK";
            return false;
        }
        return true;
    }
};

const AirValue *get_value(const AirModule &mod, const AirFunction *fn, uint32_t id) {
    if (id < mod.values.size()) {
        return &mod.values[id];
    }
    if (fn && id >= fn->module_val_base) {
        const size_t loc = id - fn->module_val_base;
        if (loc < fn->local_values.size()) {
            return &fn->local_values[loc];
        }
    }
    return nullptr;
}

uint32_t AirModule::find_function(const std::string &name) const {
    for (uint32_t i = 0; i < functions.size(); ++i) {
        if (functions[i].name == name) {
            return i;
        }
    }
    return kInvalidId;
}

AirParamAttr AirModule::get_param_attr(uint32_t param_attr_id, uint32_t param_index) const {
    AirParamAttr out;
    if (param_attr_id == 0u || param_attr_id > param_attr_lists.size()) {
        return out;
    }
    const auto &grp_ids = param_attr_lists[param_attr_id - 1u];
    for (uint32_t gid : grp_ids) {
        auto it = param_attr_groups.find(gid);
        if (it == param_attr_groups.end() || it->second.param_index != param_index) {
            continue;
        }
        const AirParamAttr &a = it->second.attr;
        if (a.align > out.align) {
            out.align = a.align;
        }
        if (a.deref_bytes > out.deref_bytes) {
            out.deref_bytes = a.deref_bytes;
        }
        out.is_byval |= a.is_byval;
        if (a.byval_type != kInvalidId)
            out.byval_type = a.byval_type;
        out.is_readonly |= a.is_readonly;
        out.is_readnone |= a.is_readnone;
        out.is_writeonly |= a.is_writeonly;
        out.is_noalias |= a.is_noalias;
        out.is_nocapture |= a.is_nocapture;
    }
    return out;
}

uint64_t AirModule::type_align_bytes(uint32_t ty_id) const {
    if (ty_id >= types.size()) {
        return 4;
    }
    const AirType &t = types[ty_id];
    switch (t.kind) {
    case TypeKind::Void:
    case TypeKind::Label:
    case TypeKind::Metadata:
    case TypeKind::Token:
    case TypeKind::Opaque:
        return 1;
    case TypeKind::Half:
    case TypeKind::BFloat:
        return 2;
    case TypeKind::Float:
        return 4;
    case TypeKind::Double:
    case TypeKind::Pointer:
    case TypeKind::OpaquePointer:
        return 8;
    case TypeKind::Integer:
        if (t.bit_width <= 8)
            return 1;
        if (t.bit_width <= 16)
            return 2;
        if (t.bit_width <= 32)
            return 4;
        if (t.bit_width <= 64)
            return 8;
        return 16;
    case TypeKind::Vector: {
        const uint64_t elem_sz = type_size_bytes(t.elem_type);
        const uint64_t n = (t.num_elems == 3) ? 4 : t.num_elems;
        const uint64_t sz = elem_sz * n;
        if (sz == 0) {
            return 1;
        }
        uint64_t p2 = 1;
        while (p2 < sz && p2 < 64) {
            p2 <<= 1;
        }
        return p2;
    }
    case TypeKind::Array:
        return type_align_bytes(t.elem_type);
    case TypeKind::Struct: {
        if (t.is_packed) {
            return 1;
        }
        uint64_t max_a = 1;
        for (uint32_t f : t.fields) {
            const uint64_t fa = type_align_bytes(f);
            if (fa > max_a) {
                max_a = fa;
            }
        }
        return max_a;
    }
    default:
        return 4;
    }
}

uint64_t AirModule::function_constant_size(uint32_t ty_id) const {
    // Metal supplies packed lanes even when the AIR global occupies a padded vector slot.
    if (ty_id < types.size() && types[ty_id].kind == TypeKind::Vector) {
        const auto &t = types[ty_id];
        return t.num_elems * type_size_bytes(t.elem_type);
    }
    return type_size_bytes(ty_id);
}

uint64_t AirModule::type_size_bytes(uint32_t ty_id) const {
    if (ty_id >= types.size()) {
        return 0;
    }
    const AirType &t = types[ty_id];
    switch (t.kind) {
    case TypeKind::Void:
    case TypeKind::Label:
    case TypeKind::Metadata:
    case TypeKind::Token:
    case TypeKind::Opaque:
        return 0;
    case TypeKind::Half:
    case TypeKind::BFloat:
        return 2;
    case TypeKind::Float:
        return 4;
    case TypeKind::Double:
    case TypeKind::Pointer:
    case TypeKind::OpaquePointer:
        return 8;
    case TypeKind::Integer:
        return (t.bit_width + 7u) / 8u;
    case TypeKind::Vector: {
        const uint64_t elem_sz = type_size_bytes(t.elem_type);
        const uint64_t n = (t.num_elems == 3) ? 4 : t.num_elems;
        return elem_sz * n;
    }
    case TypeKind::Array:
        return t.num_elems * type_size_bytes(t.elem_type);
    case TypeKind::Struct: {
        uint64_t off = 0;
        uint64_t max_a = 1;
        for (uint32_t f : t.fields) {
            const uint64_t a = t.is_packed ? 1 : type_align_bytes(f);
            if (a > max_a) {
                max_a = a;
            }
            off = (off + a - 1) & ~(a - 1);
            off += type_size_bytes(f);
        }
        return (off + max_a - 1) & ~(max_a - 1);
    }
    default:
        return 0;
    }
}

uint64_t AirModule::struct_field_offset(uint32_t struct_ty, uint32_t field_idx) const {
    if (struct_ty >= types.size() || types[struct_ty].kind != TypeKind::Struct) {
        return 0;
    }
    const AirType &t = types[struct_ty];
    uint64_t off = 0;
    for (uint32_t i = 0; i < field_idx && i < t.fields.size(); ++i) {
        const uint64_t a = t.is_packed ? 1 : type_align_bytes(t.fields[i]);
        off = (off + a - 1) & ~(a - 1);
        off += type_size_bytes(t.fields[i]);
    }
    if (field_idx < t.fields.size()) {
        const uint64_t a = t.is_packed ? 1 : type_align_bytes(t.fields[field_idx]);
        off = (off + a - 1) & ~(a - 1);
    }
    return off;
}

NVAirStatus parse_llvm_bitcode(const uint8_t *data, size_t size, AirModule &out_mod, std::string &out_err) {
    out_mod = AirModule {};
    if (!data || size < 4) {
        out_err = "bitcode buffer too small";
        return NVAIR_ERR_PARSE_BITCODE;
    }

    out_mod.source_bitcode = data;
    out_mod.source_bitcode_size = size;

    uint32_t magic = 0;
    std::memcpy(&magic, data, 4);
    if (magic == kBitcodeWrapperMagic) {
        if (size < 20) {
            out_err = "truncated LLVM bitcode wrapper header";
            return NVAIR_ERR_PARSE_BITCODE;
        }
        uint32_t offset = 0;
        uint32_t bc_sz = 0;
        std::memcpy(&offset, data + 8, 4);
        std::memcpy(&bc_sz, data + 12, 4);
        if (offset > size || bc_sz > size - offset || bc_sz < 4) {
            out_err = "LLVM bitcode wrapper payload out of bounds";
            return NVAIR_ERR_PARSE_BITCODE;
        }
        data += offset;
        size = bc_sz;
    }

    if (data[0] != 'B' || data[1] != 'C' || data[2] != 0xC0u || data[3] != 0xDEu) {
        out_err = "invalid LLVM bitcode magic";
        return NVAIR_ERR_PARSE_BITCODE;
    }

    BitcodeParser parser(data, size, out_mod, out_err);
    if (!parser.parse()) {
        if (out_err.empty()) {
            out_err = "failed to parse LLVM bitcode stream";
        }
        return parser.error_status;
    }
    return NVAIR_OK;
}

}
