#ifndef nvdriver_hevc_param_parse_hpp
#define nvdriver_hevc_param_parse_hpp

#include "hevc_test_support.hpp"

namespace apple {

struct SetDelta {
    std::vector<int> d0, u0, d1, u1;
};

inline void skipProfileTierLevel(NVHEVCBits &b, unsigned maxSub) {
    b.read(2);
    b.read(1);
    b.read(5);
    b.read(32);
    b.read(4);
    b.read(32);
    b.read(11);
    b.read(1);
    b.read(8);
    unsigned prof[8] = {}, lev[8] = {};
    for (unsigned i = 0; i < maxSub; ++i) {
        prof[i] = b.read(1);
        lev[i] = b.read(1);
    }
    if (maxSub > 0)
        for (unsigned i = maxSub; i < 8; ++i)
            b.read(2);
    for (unsigned i = 0; i < maxSub; ++i) {
        if (prof[i]) {
            b.read(32);
            b.read(32);
            b.read(24);
        }
        if (lev[i])
            b.read(8);
    }
}

inline int32_t readSe(NVHEVCBits &b) {
    const uint32_t k = b.ue(0xfffffffeU);
    return (k & 1U) ? static_cast<int32_t>((k + 1) / 2) : -static_cast<int32_t>(k / 2);
}

inline SetDelta parseStRps(NVHEVCBits &b, unsigned idx, unsigned numSets, const std::vector<SetDelta> &sets) {
    SetDelta r;
    const bool inter = idx ? b.read(1) : false;
    if (!inter) {
        const unsigned nn = b.ue(16), np = b.ue(16);
        int acc = 0;
        for (unsigned i = 0; i < nn; ++i) {
            acc -= static_cast<int>(b.ue(0x7fff)) + 1;
            r.d0.push_back(acc);
            r.u0.push_back(b.read(1));
        }
        acc = 0;
        for (unsigned i = 0; i < np; ++i) {
            acc += static_cast<int>(b.ue(0x7fff)) + 1;
            r.d1.push_back(acc);
            r.u1.push_back(b.read(1));
        }
        return r;
    }
    const unsigned deltaIdx = idx == numSets ? b.ue(idx - 1) + 1 : 1;
    const SetDelta &ref = sets[idx - deltaIdx];
    const int sign = b.read(1);
    const int abs = static_cast<int>(b.ue(0x7fff)) + 1;
    const int dRps = (1 - 2 * sign) * abs;
    const size_t nn = ref.d0.size(), np = ref.d1.size();
    std::vector<int> used(nn + np + 1), use(nn + np + 1);
    for (size_t j = 0; j <= nn + np; ++j) {
        used[j] = b.read(1);
        use[j] = used[j] ? 1 : b.read(1);
    }
    for (int j = static_cast<int>(np) - 1; j >= 0; --j) {
        const int d = ref.d1[j] + dRps;
        if (d < 0 && use[nn + j]) {
            r.d0.push_back(d);
            r.u0.push_back(used[nn + j]);
        }
    }
    if (dRps < 0 && use[nn + np]) {
        r.d0.push_back(dRps);
        r.u0.push_back(used[nn + np]);
    }
    for (size_t j = 0; j < nn; ++j) {
        const int d = ref.d0[j] + dRps;
        if (d < 0 && use[j]) {
            r.d0.push_back(d);
            r.u0.push_back(used[j]);
        }
    }
    for (int j = static_cast<int>(nn) - 1; j >= 0; --j) {
        const int d = ref.d0[j] + dRps;
        if (d > 0 && use[j]) {
            r.d1.push_back(d);
            r.u1.push_back(used[j]);
        }
    }
    if (dRps > 0 && use[nn + np]) {
        r.d1.push_back(dRps);
        r.u1.push_back(used[nn + np]);
    }
    for (size_t j = 0; j < np; ++j) {
        const int d = ref.d1[j] + dRps;
        if (d > 0 && use[nn + j]) {
            r.d1.push_back(d);
            r.u1.push_back(used[nn + j]);
        }
    }
    return r;
}

inline void diagScan(unsigned n, unsigned *xs, unsigned *ys) {
    unsigned i = 0, x = 0;
    int y = 0;
    while (i < n * n) {
        while (y >= 0) {
            if (x < n && static_cast<unsigned>(y) < n) {
                xs[i] = x;
                ys[i] = static_cast<unsigned>(y);
                ++i;
            }
            --y;
            ++x;
        }
        y = static_cast<int>(x);
        x = 0;
    }
}

inline void writeDefaultScaling(Blob &blob) {
    unsigned xs[64], ys[64];
    diagScan(8, xs, ys);
    auto put = [&](size_t offset, uint32_t value) { memcpy(&blob.sps[0x1158 + offset], &value, 4); };
    for (unsigned size = 0; size < 4; ++size) {
        const unsigned n = size ? 8 : 4;
        for (unsigned m = 0; m < (size == 3 ? 2U : 6U); ++m) {
            const bool intra = size == 3 ? m == 0 : m < 3;
            for (unsigned i = 0; i < n * n; ++i) {
                const unsigned x = size ? xs[i] : i % 4, y = size ? ys[i] : i / 4;
                const uint32_t v = size == 0 ? 16 : intra ? kDefaultIntra8[i] : kDefaultInter8[i];
                put(0xac + (size * 6 + m) * 256 + 4 * (y * n + x), v);
            }
        }
    }
    for (unsigned m = 0; m < 6; ++m)
        put(0x18ac + 4 * m, 16);
    put(0x18ac + 24, 16);
    put(0x18ac + 28, 16);
}

struct SpsInfo {
    unsigned width, height, depth, log2PocLsb, numSets;
    bool scaling;
};

inline SpsInfo parseSps(const TestNal &nal, Blob &blob) {
    NVHEVCBits b(nal.bytes.data() + 2, nal.bytes.size() - 2);
    SpsInfo info {};
    b.read(4);
    const unsigned maxSub = b.read(3);
    b.read(1);
    skipProfileTierLevel(b, maxSub);
    b.ue(15);
    const unsigned chroma = b.ue(3);
    CHECK(chroma == 1);
    blob.s<uint32_t>(0xe08, chroma);
    info.width = b.ue(16384);
    info.height = b.ue(16384);
    blob.s<uint32_t>(0xe10, info.width);
    blob.s<uint32_t>(0xe14, info.height);
    if (b.read(1)) {
        for (unsigned i = 0; i < 4; ++i)
            b.ue(8192);
    }
    const unsigned depthLuma = b.ue(8), depthChroma = b.ue(8);
    blob.s<uint32_t>(0xe2c, depthLuma);
    blob.s<uint32_t>(0xe30, depthChroma);
    info.depth = 8 + depthLuma;
    const unsigned pocRaw = b.ue(12);
    blob.s<uint32_t>(0xe34, pocRaw);
    info.log2PocLsb = pocRaw + 4;
    const bool ordering = b.read(1);
    for (unsigned i = ordering ? 0 : maxSub; i <= maxSub; ++i) {
        const unsigned dec = b.ue(15);
        b.ue(15);
        b.ue(0xffff);
        blob.s<uint32_t>(0xe3c + 4 * i, dec);
    }
    blob.s<uint32_t>(0x113c, b.ue(3));
    blob.s<uint32_t>(0x1140, b.ue(3));
    blob.s<uint32_t>(0x1144, b.ue(3));
    blob.s<uint32_t>(0x1148, b.ue(3));
    blob.s<uint32_t>(0x114c, b.ue(5));
    blob.s<uint32_t>(0x1150, b.ue(5));
    const bool scaling = b.read(1);
    info.scaling = scaling;
    blob.s<uint8_t>(0x1154, scaling);
    if (scaling) {
        CHECK(!b.read(1));
        writeDefaultScaling(blob);
    }
    blob.s<uint8_t>(0x2a34, b.read(1));
    blob.s<uint8_t>(0x2a35, b.read(1));
    const bool pcm = b.read(1);
    blob.s<uint8_t>(0x2a36, pcm);
    if (pcm) {
        blob.s<uint32_t>(0x2a38, b.read(4));
        blob.s<uint32_t>(0x2a3c, b.read(4));
        blob.s<uint32_t>(0x2a40, b.ue(2));
        blob.s<uint32_t>(0x2a44, b.ue(2));
        blob.s<uint8_t>(0x2a48, b.read(1));
    }
    info.numSets = b.ue(64);
    blob.s<uint32_t>(0x2a4c, info.numSets);
    std::vector<SetDelta> sets;
    for (unsigned i = 0; i < info.numSets; ++i) {
        sets.push_back(parseStRps(b, i, info.numSets, sets));
        blob.rps(i, sets[i].d0, sets[i].u0, sets[i].d1, sets[i].u1);
    }
    const bool lt = b.read(1);
    blob.s<uint8_t>(0x8dd8, lt);
    if (lt) {
        const unsigned n = b.ue(32);
        blob.s<uint32_t>(0x8ddc, n);
        for (unsigned i = 0; i < n; ++i) {
            blob.s<uint32_t>(0x8de0 + 4 * i, b.read(info.log2PocLsb));
            blob.s<uint8_t>(0x8e60 + i, b.read(1));
        }
    }
    blob.s<uint8_t>(0x8e80, b.read(1));
    blob.s<uint8_t>(0x8e81, b.read(1));
    CHECK(b.ok());
    return info;
}

inline void parsePps(const TestNal &nal, Blob &blob) {
    NVHEVCBits b(nal.bytes.data() + 2, nal.bytes.size() - 2);
    blob.p<uint32_t>(0x00, b.ue(63));
    blob.p<uint32_t>(0x04, b.ue(15));
    blob.p<uint8_t>(0x08, b.read(1));
    blob.p<uint8_t>(0x09, b.read(1));
    blob.p<uint32_t>(0x0c, b.read(3));
    blob.p<uint8_t>(0x10, b.read(1));
    blob.p<uint8_t>(0x11, b.read(1));
    blob.p<uint32_t>(0x14, b.ue(14));
    blob.p<uint32_t>(0x18, b.ue(14));
    blob.p<int32_t>(0x1c, readSe(b));
    blob.p<uint8_t>(0x20, b.read(1));
    blob.p<uint8_t>(0x21, b.read(1));
    const bool cuQp = b.read(1);
    blob.p<uint8_t>(0x22, cuQp);
    if (cuQp)
        blob.p<uint32_t>(0x24, b.ue(3));
    blob.p<int32_t>(0x28, readSe(b));
    blob.p<int32_t>(0x2c, readSe(b));
    blob.p<uint8_t>(0x30, b.read(1));
    blob.p<uint8_t>(0x31, b.read(1));
    blob.p<uint8_t>(0x32, b.read(1));
    blob.p<uint8_t>(0x33, b.read(1));
    const bool tiles = b.read(1);
    blob.p<uint8_t>(0x34, tiles);
    blob.p<uint8_t>(0x35, b.read(1));
    if (tiles) {
        const unsigned cols = b.ue(19), rows = b.ue(21);
        blob.p<uint32_t>(0x38, cols);
        blob.p<uint32_t>(0x3c, rows);
        const bool uniform = b.read(1);
        blob.p<uint8_t>(0x40, uniform);
        if (!uniform) {
            for (unsigned i = 0; i < cols; ++i)
                blob.p<uint32_t>(0x44 + 4 * i, b.ue(1000));
            for (unsigned i = 0; i < rows; ++i)
                blob.p<uint32_t>(0x94 + 4 * i, b.ue(1000));
        }
        blob.p<uint8_t>(0xec, b.read(1));
    }
    blob.p<uint8_t>(0xed, b.read(1));
    const bool deblock = b.read(1);
    blob.p<uint8_t>(0xee, deblock);
    if (deblock) {
        blob.p<uint8_t>(0xef, b.read(1));
        const bool disabled = b.read(1);
        blob.p<uint8_t>(0xf0, disabled);
        if (!disabled) {
            blob.p<int32_t>(0xf4, readSe(b));
            blob.p<int32_t>(0xf8, readSe(b));
        }
    }
    CHECK(!b.read(1));
    blob.p<uint8_t>(0x19dc, b.read(1));
    blob.p<uint32_t>(0x19e0, b.ue(4));
    blob.p<uint8_t>(0x19e4, b.read(1));
    CHECK(b.ok());
}

}

#endif
