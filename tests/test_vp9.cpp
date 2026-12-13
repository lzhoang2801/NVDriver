#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <NVGeForce/NVVideoCodecs.hpp>
#include <NVGeForce/NVVideoVP9Decode.hpp>

#include "hevc_test_support.hpp"
#include "nvva_vp9.hpp"

static std::string gData;

struct VpBits {
    std::vector<uint8_t> out;
    unsigned used = 0;
    uint64_t pos = 0;
    void put(uint32_t value, unsigned n) {
        for (unsigned i = 0; i < n; ++i) {
            if (!used)
                out.push_back(0);
            out.back() |= static_cast<uint8_t>(((value >> (n - 1 - i)) & 1U) << (7 - used));
            used = (used + 1) & 7U;
            ++pos;
        }
    }
    void sgn(int v, unsigned n) {
        put(static_cast<uint32_t>(v < 0 ? -v : v), n);
        put(v < 0, 1);
    }
};

struct BoolEnc {
    std::vector<uint8_t> buf;
    uint32_t low = 0, range = 255;
    int count = -24;
    void write(unsigned bit, unsigned prob) {
        const uint32_t split = 1 + (((range - 1) * prob) >> 8);
        uint32_t r = split;
        if (bit) {
            low += split;
            r = range - split;
        }
        int shift = 0;
        while ((r << shift) < 128)
            ++shift;
        r <<= shift;
        count += shift;
        if (count >= 0) {
            const int offset = shift - count;
            if ((low << (offset - 1)) & 0x80000000U) {
                int x = static_cast<int>(buf.size()) - 1;
                while (x >= 0 && buf[x] == 0xff) {
                    buf[x] = 0;
                    --x;
                }
                buf[x] += 1;
            }
            buf.push_back(static_cast<uint8_t>((low >> (24 - offset)) & 0xff));
            low <<= offset;
            shift = count;
            low &= 0xffffff;
            count -= 8;
        }
        low <<= shift;
        range = r;
    }
    void lit(unsigned n, uint32_t v) {
        for (unsigned i = 0; i < n; ++i)
            write((v >> (n - 1 - i)) & 1U, 128);
    }
    std::vector<uint8_t> finish() {
        for (int i = 0; i < 32; ++i)
            write(0, 128);
        if ((buf.back() & 0xe0) == 0xc0)
            buf.push_back(0);
        return buf;
    }
};

static void termSubexp(BoolEnc &e, int d) {
    if (d < 16) {
        e.lit(1, 0);
        e.lit(4, d);
    } else if (d < 32) {
        e.lit(1, 1);
        e.lit(1, 0);
        e.lit(4, d - 16);
    } else if (d < 64) {
        e.lit(2, 3);
        e.lit(1, 0);
        e.lit(5, d - 32);
    } else if (d < 129) {
        e.lit(3, 7);
        e.lit(7, d - 64);
    } else {
        e.lit(3, 7);
        e.lit(7, (d + 1) >> 1);
        e.lit(1, d & 1 ? 0 : 1);
    }
}

struct Hdr {
    int profile = 0, high = 0, showExisting = 0, showIdx = 0;
    int frameType = 0, show = 1, er = 0, intraOnly = 0, reset = 0;
    int refresh = 0xff, refIdx[3] = {0, 1, 2}, bias[3] = {0, 0, 0};
    int sizeFromRef = -1, w = 128, h = 72, renderDiff = 0;
    int hp = 0, switchable = 1, literal = 0;
    int refreshCtx = 1, parallel = 0, ctxIdx = 0;
    int lfLevel = 10, sharp = 0, lfDelta = 1, lfUpdate = 0;
    int lfRefUpd[4] = {0, 0, 0, 0}, lfRefVal[4] = {0, 0, 0, 0}, lfModeUpd[2] = {0, 0}, lfModeVal[2] = {0, 0};
    int baseQ = 40, dq[3] = {0, 0, 0};
    int seg = 0, segMap = 0, segTemporal = 0, segData = 0, segAbs = 0;
    int segTree[7] = {255, 255, 255, 255, 255, 255, 255}, segPred[3] = {255, 255, 255};
    int segEnable[8][4] = {}, segValue[8][4] = {};
    int tileColInc = 0, tileRowsBits = 0;
    unsigned compressed = 1;
};

static void writeProb(VpBits &b, int p) {
    if (p == 255) {
        b.put(0, 1);
    } else {
        b.put(1, 1);
        b.put(static_cast<uint32_t>(p), 8);
    }
}

static std::vector<uint8_t> uncompressed(const Hdr &h, uint32_t *tileColsLog2 = nullptr) {
    VpBits b;
    b.put(2, 2);
    b.put(h.profile & 1, 1);
    b.put(h.profile >> 1, 1);
    if (h.profile == 3)
        b.put(0, 1);
    b.put(h.showExisting, 1);
    if (h.showExisting) {
        b.put(h.showIdx, 3);
        return b.out;
    }
    b.put(h.frameType, 1);
    b.put(h.show, 1);
    b.put(h.er, 1);
    auto sync = [&]() {
        b.put(0x49, 8);
        b.put(0x83, 8);
        b.put(0x42, 8);
    };
    auto color = [&]() {
        if (h.profile >= 2)
            b.put(h.high, 1);
        b.put(2, 3);
        b.put(0, 1);
    };
    auto size = [&]() {
        b.put(h.w - 1, 16);
        b.put(h.h - 1, 16);
        b.put(h.renderDiff, 1);
        if (h.renderDiff) {
            b.put(h.w - 1, 16);
            b.put(h.h - 1, 16);
        }
    };
    if (h.frameType == 0) {
        sync();
        color();
        size();
    } else {
        if (!h.show)
            b.put(h.intraOnly, 1);
        if (!h.er)
            b.put(h.reset, 2);
        if (h.intraOnly) {
            sync();
            if (h.profile > 0)
                color();
            b.put(h.refresh, 8);
            size();
        } else {
            b.put(h.refresh, 8);
            for (int i = 0; i < 3; ++i) {
                b.put(h.refIdx[i], 3);
                b.put(h.bias[i], 1);
            }
            for (int i = 0; i < 3; ++i) {
                if (h.sizeFromRef == i) {
                    b.put(1, 1);
                    break;
                }
                b.put(0, 1);
            }
            if (h.sizeFromRef < 0) {
                b.put(h.w - 1, 16);
                b.put(h.h - 1, 16);
            }
            b.put(h.renderDiff, 1);
            if (h.renderDiff) {
                b.put(h.w - 1, 16);
                b.put(h.h - 1, 16);
            }
            b.put(h.hp, 1);
            b.put(h.switchable, 1);
            if (!h.switchable)
                b.put(h.literal, 2);
        }
    }
    if (!h.er) {
        b.put(h.refreshCtx, 1);
        b.put(h.parallel, 1);
    }
    b.put(h.ctxIdx, 2);
    b.put(h.lfLevel, 6);
    b.put(h.sharp, 3);
    b.put(h.lfDelta, 1);
    if (h.lfDelta) {
        b.put(h.lfUpdate, 1);
        if (h.lfUpdate) {
            for (int i = 0; i < 4; ++i) {
                b.put(h.lfRefUpd[i], 1);
                if (h.lfRefUpd[i])
                    b.sgn(h.lfRefVal[i], 6);
            }
            for (int i = 0; i < 2; ++i) {
                b.put(h.lfModeUpd[i], 1);
                if (h.lfModeUpd[i])
                    b.sgn(h.lfModeVal[i], 6);
            }
        }
    }
    b.put(h.baseQ, 8);
    for (int i = 0; i < 3; ++i) {
        b.put(h.dq[i] != 0, 1);
        if (h.dq[i])
            b.sgn(h.dq[i], 4);
    }
    b.put(h.seg, 1);
    if (h.seg) {
        b.put(h.segMap, 1);
        if (h.segMap) {
            for (int i = 0; i < 7; ++i)
                writeProb(b, h.segTree[i]);
            b.put(h.segTemporal, 1);
            if (h.segTemporal)
                for (int i = 0; i < 3; ++i)
                    writeProb(b, h.segPred[i]);
        }
        b.put(h.segData, 1);
        if (h.segData) {
            b.put(h.segAbs, 1);
            static const int bitsFor[4] = {8, 6, 2, 0};
            static const int sgnFor[4] = {1, 1, 0, 0};
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 4; ++j) {
                    b.put(h.segEnable[i][j], 1);
                    if (h.segEnable[i][j]) {
                        b.put(static_cast<uint32_t>(abs(h.segValue[i][j])), bitsFor[j]);
                        if (sgnFor[j])
                            b.put(h.segValue[i][j] < 0, 1);
                    }
                }
        }
    }
    const unsigned miCols = (h.w + 7) >> 3, sb64 = (miCols + 7) >> 3;
    unsigned minLog2 = 0;
    while ((64U << minLog2) < sb64)
        ++minLog2;
    unsigned maxLog2 = 1;
    while ((sb64 >> maxLog2) >= 4)
        ++maxLog2;
    --maxLog2;
    unsigned log2 = minLog2;
    for (int i = 0; i < h.tileColInc && log2 < maxLog2; ++i, ++log2)
        b.put(1, 1);
    if (log2 < maxLog2)
        b.put(0, 1);
    if (tileColsLog2)
        *tileColsLog2 = log2;
    b.put(h.tileRowsBits > 0, 1);
    if (h.tileRowsBits > 0)
        b.put(h.tileRowsBits > 1, 1);
    b.put(h.compressed, 16);
    return b.out;
}

struct CompOpts {
    int txMode = 3;
    int firstDelta = -1;
    bool compound = false;
    bool select = false;
    bool interp = false;
    bool allowHp = false;
};

static std::vector<uint8_t> compressedHeader(bool intra, bool lossless, const CompOpts &o) {
    BoolEnc e;
    e.write(0, 128);
    auto noUpdate = [&]() { e.write(0, 252); };
    bool first = true;
    auto diff = [&]() {
        if (first && o.firstDelta >= 0) {
            first = false;
            e.write(1, 252);
            termSubexp(e, o.firstDelta);
        } else {
            first = false;
            noUpdate();
        }
    };
    int tx = o.txMode;
    if (!lossless) {
        e.lit(2, tx > 3 ? 3 : tx);
        if (tx >= 3)
            e.lit(1, tx == 4);
    } else {
        tx = 0;
    }
    if (tx == 4)
        for (int i = 0; i < 12; ++i)
            noUpdate();
    static const int biggest[5] = {0, 1, 2, 3, 3};
    for (int t = 0; t <= biggest[tx]; ++t) {
        if (o.firstDelta >= 0 && first && t == 0) {
            e.lit(1, 1);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    for (int k = 0; k < 6; ++k)
                        for (int l = 0; l < (k == 0 ? 3 : 6); ++l)
                            for (int m = 0; m < 3; ++m)
                                diff();
        } else {
            e.lit(1, 0);
        }
    }
    for (int i = 0; i < 3; ++i)
        noUpdate();
    if (!intra) {
        for (int i = 0; i < 21; ++i)
            noUpdate();
        if (o.interp)
            for (int i = 0; i < 8; ++i)
                noUpdate();
        for (int i = 0; i < 4; ++i)
            noUpdate();
        if (o.compound) {
            e.lit(1, 1);
            e.lit(1, o.select);
        }
        if (o.compound && o.select)
            for (int i = 0; i < 5; ++i)
                noUpdate();
        const bool single = !o.compound, compoundOnly = o.compound && !o.select;
        if (!compoundOnly)
            for (int i = 0; i < 10; ++i)
                noUpdate();
        if (!single)
            for (int i = 0; i < 5; ++i)
                noUpdate();
        for (int i = 0; i < 36 + 48; ++i)
            noUpdate();
        for (int i = 0; i < 3; ++i)
            e.write(0, 252);
        for (int i = 0; i < 2 * (1 + 10 + 1 + 10); ++i)
            e.write(0, 252);
        for (int i = 0; i < 2 * (6 + 3); ++i)
            e.write(0, 252);
        if (o.allowHp)
            for (int i = 0; i < 4; ++i)
                e.write(0, 252);
    }
    return e.finish();
}

static std::vector<uint8_t> tileData(unsigned tiles, unsigned bytesPerTile) {
    std::vector<uint8_t> d;
    for (unsigned i = 0; i < tiles; ++i) {
        if (i + 1 != tiles)
            for (int k = 3; k >= 0; --k)
                d.push_back(static_cast<uint8_t>(bytesPerTile >> (8 * k)));
        for (unsigned k = 0; k < bytesPerTile; ++k)
            d.push_back(static_cast<uint8_t>(0x80 + k));
    }
    return d;
}

struct Built {
    std::vector<uint8_t> frame;
    NVVP9Picture pic;
};

static Built build(Hdr h, const CompOpts &o, unsigned sessionW, unsigned sessionH, unsigned depth) {
    uint32_t tc = 0;
    const bool lossless = !h.baseQ && !h.dq[0] && !h.dq[1] && !h.dq[2];
    h.compressed = 1;
    uncompressed(h, &tc);
    auto comp = compressedHeader(h.frameType == 0 || h.intraOnly, lossless, o);
    h.compressed = static_cast<unsigned>(comp.size());
    auto un = uncompressed(h, &tc);
    const unsigned tiles = (1U << tc) << h.tileRowsBits;
    auto tl = tileData(tiles, 17);
    Built b;
    b.frame = un;
    b.frame.insert(b.frame.end(), comp.begin(), comp.end());
    b.frame.insert(b.frame.end(), tl.begin(), tl.end());
    memset(&b.pic, 0, sizeof(b.pic));
    b.pic.sessionWidth = static_cast<uint16_t>(sessionW);
    b.pic.sessionHeight = static_cast<uint16_t>(sessionH);
    b.pic.width = static_cast<uint16_t>(h.sizeFromRef >= 0 ? 0 : h.w);
    b.pic.height = static_cast<uint16_t>(h.sizeFromRef >= 0 ? 0 : h.h);
    b.pic.profile = static_cast<uint8_t>(h.profile);
    b.pic.bitDepth = static_cast<uint8_t>(depth);
    b.pic.frameType = static_cast<uint8_t>(h.frameType);
    b.pic.showFrame = static_cast<uint8_t>(h.show);
    b.pic.errorResilient = static_cast<uint8_t>(h.er);
    b.pic.intraOnly = static_cast<uint8_t>(h.intraOnly);
    b.pic.refreshFlags = static_cast<uint8_t>(h.frameType == 0 ? 0xff : h.refresh);
    if (h.frameType != 0 && !h.intraOnly)
        for (int i = 0; i < 3; ++i)
            b.pic.refIdx[i] = static_cast<uint8_t>(h.refIdx[i]);
    b.pic.uncompressedBytes = static_cast<uint32_t>(un.size());
    b.pic.compressedBytes = static_cast<uint32_t>(comp.size());
    b.pic.frameBytes = static_cast<uint32_t>(b.frame.size());
    return b;
}

struct Sim {
    std::unique_ptr<NVVP9Tracker> cur{new NVVP9Tracker}, next{new NVVP9Tracker};
    NVVP9Frame f {};
    NVVP9Plan plan {};
    uint32_t tile = 0;
    NVVP9Admit session {};
    Sim(unsigned w, unsigned h, unsigned depth, unsigned minDim = 8) {
        cur->reset();
        session = {w, h, depth, minDim};
    }
    bool admit(const NVVP9Picture &pic, std::vector<uint8_t> frame) {
        const uint32_t bytes = static_cast<uint32_t>(frame.size());
        frame.resize(frame.size() + 64);
        if (!nvValidateVP9Picture(pic, bytes))
            return false;
        return nvVP9Admit(pic, frame.data(), bytes, *cur, *next, session, f, plan, tile);
    }
    void commit() { *cur = *next; }
};

static uint32_t rngState = 12345;
static uint32_t rnd() {
    rngState = rngState * 1664525U + 1013904223U;
    return rngState >> 8;
}

static void fillCounts(nvdec_vp9EntropyCounts_t &c, unsigned scale) {
    uint32_t *p = reinterpret_cast<uint32_t *>(&c);
    for (size_t i = 0; i < sizeof(c) / 4; ++i)
        p[i] = rnd() % scale;
    for (unsigned t = 0; t < 4; ++t)
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned k = 0; k < 6; ++k)
                    for (unsigned l = 0; l < 6; ++l) {
                        const unsigned *n = t == 0   ? c.countCoeffs[i][j][k][l]
                                            : t == 1 ? c.countCoeffs8x8[i][j][k][l]
                                            : t == 2 ? c.countCoeffs16x16[i][j][k][l]
                                                     : c.countCoeffs32x32[i][j][k][l];
                        c.countEobs[t][i][j][k][l] = n[3] + rnd() % scale;
                    }
}

static std::vector<std::vector<uint8_t>> readIvf(const std::string &path) {
    const auto d = readFile(path);
    CHECK(d.size() > 32 && !memcmp(d.data(), "DKIF", 4));
    std::vector<std::vector<uint8_t>> out;
    size_t pos = 32;
    while (pos + 12 <= d.size()) {
        const uint32_t size = d[pos] | (d[pos + 1] << 8) | (d[pos + 2] << 16) | (static_cast<uint32_t>(d[pos + 3]) << 24);
        pos += 12;
        CHECK(pos + size <= d.size());
        out.emplace_back(d.begin() + pos, d.begin() + pos + size);
        pos += size;
    }
    return out;
}

static std::vector<std::vector<uint8_t>> superframe(const std::vector<uint8_t> &p) {
    std::vector<std::vector<uint8_t>> out;
    const size_t n = p.size();
    const uint8_t last = p.back();
    if ((last & 0xe0) == 0xc0) {
        const unsigned szb = ((last >> 3) & 3) + 1, nf = (last & 7) + 1;
        const size_t idx = 2 + nf * szb;
        if (n >= idx && p[n - idx] == last) {
            const uint8_t *q = p.data() + n - idx + 1;
            size_t off = 0;
            for (unsigned i = 0; i < nf; ++i) {
                size_t sz = 0;
                for (unsigned j = 0; j < szb; ++j)
                    sz |= static_cast<size_t>(*q++) << (8 * j);
                CHECK(off + sz <= n - idx);
                if (sz)
                    out.emplace_back(p.begin() + off, p.begin() + off + sz);
                off += sz;
            }
            return out;
        }
    }
    out.push_back(p);
    return out;
}

typedef std::map<std::string, int64_t> Line;

static std::vector<Line> readExpect(const std::string &path) {
    const auto d = readFile(path);
    std::string text(d.begin(), d.end());
    std::vector<Line> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos)
            end = text.size();
        std::string line = text.substr(pos, end - pos);
        pos = end + 1;
        Line l;
        size_t i = line.find(' ');
        while (i != std::string::npos && i < line.size()) {
            size_t next = line.find(' ', i + 1);
            std::string tok = line.substr(i + 1, next == std::string::npos ? std::string::npos : next - i - 1);
            const size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                const std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
                const size_t comma = val.find(',');
                if (comma == std::string::npos) {
                    l[key] = atoll(val.c_str());
                } else {
                    size_t s = 0;
                    int k = 0;
                    while (s <= val.size()) {
                        size_t c = val.find(',', s);
                        l[key + std::to_string(k++)] = atoll(val.substr(s, c == std::string::npos ? std::string::npos : c - s).c_str());
                        if (c == std::string::npos)
                            break;
                        s = c + 1;
                    }
                }
            }
            i = next;
        }
        if (!l.empty())
            out.push_back(l);
    }
    return out;
}

static std::unique_ptr<nvva::avd::Vp9Picture> appleFrom(const Line &l, const std::vector<uint8_t> &frame, const uint8_t *base) {
    std::unique_ptr<nvva::avd::Vp9Picture> a(static_cast<nvva::avd::Vp9Picture *>(calloc(1, sizeof(nvva::avd::Vp9Picture))));
    a->frame = base;
    a->frameSize = static_cast<uint32_t>(frame.size());
    uint8_t *h = a->hdr;
    auto put32 = [&](size_t o, uint32_t v) { memcpy(h + o, &v, 4); };
    h[nvva::vp9::hdrShowExisting] = static_cast<uint8_t>(l.at("showex"));
    h[nvva::vp9::hdrFrameType] = static_cast<uint8_t>(!l.at("key"));
    h[nvva::vp9::hdrShowFrame] = static_cast<uint8_t>(l.at("show"));
    h[nvva::vp9::hdrErrorResilient] = static_cast<uint8_t>(l.at("er"));
    h[nvva::vp9::hdrIntraOnly] = static_cast<uint8_t>(l.at("intra"));
    h[nvva::vp9::hdrRefresh] = static_cast<uint8_t>(l.at("refresh"));
    h[nvva::vp9::hdrProfile] = static_cast<uint8_t>(l.at("profile"));
    h[nvva::vp9::hdrBitDepth] = static_cast<uint8_t>(l.at("depth"));
    put32(nvva::vp9::hdrWidth, static_cast<uint32_t>(l.at("w")));
    put32(nvva::vp9::hdrHeight, static_cast<uint32_t>(l.at("h")));
    const uint16_t comp = static_cast<uint16_t>(l.at("comp"));
    memcpy(h + nvva::vp9::hdrCompressedSize, &comp, 2);
    h[nvva::vp9::hdrUncompressedSize] = static_cast<uint8_t>(l.at("unc"));
    for (int i = 0; i < 3; ++i)
        h[nvva::vp9::hdrRefIdx + i] = static_cast<uint8_t>(l.at("ref" + std::to_string(i)));
    return a;
}

static void compareHeader(const NVVP9Frame &f, const Line &l) {
    CHECK(f.profile == l.at("profile"));
    CHECK(f.frameType == !l.at("key"));
    CHECK(f.showFrame == l.at("show"));
    CHECK(f.errorResilient == l.at("er"));
    CHECK(f.intraOnly == l.at("intra"));
    CHECK(f.refreshFlags == l.at("refresh"));
    CHECK(f.width == l.at("w") && f.height == l.at("h"));
    CHECK(f.bitDepth == l.at("depth"));
    if (!l.at("key") && !l.at("intra")) {
        for (int i = 0; i < 3; ++i) {
            CHECK(f.refIdx[i] == l.at("ref" + std::to_string(i)));
            CHECK(f.signBias[i + 1] == l.at("bias" + std::to_string(i)));
        }
        CHECK(f.allowHp == l.at("hp"));
        static const uint8_t literalToType[4] = {kNVVP9Smooth, kNVVP9EightTap, kNVVP9Sharp, kNVVP9Bilinear};
        const int interp = static_cast<int>(l.at("interp"));
        CHECK(f.interpFilter == (interp == 4 ? kNVVP9Switchable : literalToType[interp]));
    }
    if (!l.at("er")) {
        CHECK(f.refreshContext == l.at("rctx"));
        CHECK(f.parallel == l.at("par"));
    } else {
        CHECK(!f.refreshContext && f.parallel);
    }
    if (!l.at("key") && !l.at("intra") && !l.at("er"))
        CHECK(f.contextIdx == l.at("ctx"));
    CHECK(f.lfLevel == l.at("lf") && f.lfSharpness == l.at("sharp"));
    CHECK(f.baseQ == l.at("q"));
    CHECK(f.deltaQYDc == l.at("dq0") && f.deltaQUvDc == l.at("dq1") && f.deltaQUvAc == l.at("dq2"));
    CHECK(f.segEnabled == l.at("seg") && f.segUpdateMap == l.at("segmap"));
    CHECK(f.segTemporal == l.at("segtemp") && f.segUpdateData == l.at("segdata"));
    CHECK(f.tileColsLog2 == l.at("tcols") && f.tileRowsLog2 == l.at("trows"));
    CHECK(f.compressedBytes == l.at("comp") && f.uncompressedBytes == l.at("unc"));
}

static std::vector<uint32_t> opcodes(const NVVideoVp9Upload &u, uint32_t words, std::vector<uint32_t> &values) {
    std::vector<uint32_t> offsets;
    uint32_t i = 0;
    while (i < words) {
        const uint32_t w = u.commands[i++];
        if ((w >> 29) != 1)
            break;
        const uint32_t count = (w >> 16) & 0x1fff, offset = (w & 0xfff) << 2;
        for (uint32_t k = 0; k < count; ++k) {
            offsets.push_back(offset >> 2);
            values.push_back(u.commands[i++]);
        }
        if (offset == NVC5B0_SEMAPHORE_D)
            break;
    }
    return offsets;
}

static void checkPacking(const NVVP9Frame &f, const NVVP9Tracker &st, const NVVP9Plan &plan, unsigned sessW, unsigned sessH,
                         unsigned depth, const Line &l, bool intraTop) {
    NVVP9Layout lay {};
    CHECK(lay.derive(sessW, sessH, depth, intraTop));
    auto up = std::unique_ptr<NVVideoVp9Upload>(new NVVideoVp9Upload);
    up->pack(f, st, plan, lay, 1234);
    const auto &s = up->pic;
    CHECK(s.stream_len == 1234 && s.tileformat == 1 && s.gob_height == 0);
    CHECK(s.width == f.width && s.height == f.height);
    CHECK(s.framestride[0] == lay.pitch / lay.bps && s.framestride[1] == s.framestride[0]);
    CHECK(s.keyFrame == l.at("key") && s.errorResilient == l.at("er") && s.intraOnly == l.at("intra"));
    CHECK(s.qpYAc == l.at("q") && s.loopFilterLevel == l.at("lf") && s.loopFilterSharpness == l.at("sharp"));
    CHECK(s.log2_tile_columns == l.at("tcols") && s.log2_tile_rows == l.at("trows"));
    CHECK(s.segmentEnabled == l.at("seg"));
    CHECK(s.v1.bit_depth == depth && s.lossless == f.lossless);
    CHECK(s.ref0_width == plan.refWidth[0] && s.ref1_height == plan.refHeight[1] && s.ref2_stride[0] == s.framestride[0]);
    if (!l.at("key") && !l.at("intra")) {
        const int interp = static_cast<int>(l.at("interp"));
        CHECK(s.mcomp_filter_type == interp);
        for (int i = 0; i < 3; ++i)
            CHECK(s.refFrameSignBias[i + 1] == l.at("bias" + std::to_string(i)));
    }
    CHECK(s.Vp9BsdCtrlOffset == (lay.fltBsd >> 8) && s.v1.Vp9FltAboveOffset == (lay.fltAbove >> 8));
    CHECK(s.modeRefLfEnabled == st.lfDeltaEnabled && s.mbRefLfDelta[0] == st.lfRefDeltas[0]);

    const uint64_t uploadVa = 0x10000000, areaVa = 0x40000000;
    const uint32_t words = up->encode(plan, lay, uploadVa, uploadVa + sizeof(NVVideoVp9Upload), areaVa, intraTop);
    CHECK(words > 40 && words <= 96);
    std::vector<uint32_t> values;
    const auto ops = opcodes(*up, words, values);
    CHECK(ops.size() >= 14);
    unsigned k = 0;
    const uint32_t wantOffsets[] = {NVC5B0_SET_APPLICATION_ID, NVC5B0_SET_CONTROL_PARAMS, NVC5B0_SET_DRV_PIC_SETUP_OFFSET,
                                    NVC5B0_SET_IN_BUF_BASE_OFFSET, NVC5B0_SET_PICTURE_INDEX, NVC5B0_SET_NVDEC_STATUS_OFFSET,
                                    NVC5B0_VP9_SET_PROB_TAB_BUF_OFFSET, NVC5B0_VP9_SET_CTX_COUNTER_BUF_OFFSET,
                                    NVC5B0_VP9_SET_SEGMENT_READ_BUF_OFFSET, NVC5B0_VP9_SET_SEGMENT_WRITE_BUF_OFFSET,
                                    NVC5B0_VP9_SET_TILE_SIZE_BUF_OFFSET, NVC5B0_VP9_SET_COL_MVWRITE_BUF_OFFSET,
                                    NVC5B0_VP9_SET_COL_MVREAD_BUF_OFFSET, NVC5B0_VP9_SET_FILTER_BUFFER_OFFSET};
    for (uint32_t o : wantOffsets)
        CHECK(ops[k++] == (o >> 2));
    if (intraTop)
        CHECK(ops[k++] == (NVC7B0_SET_INTRA_TOP_BUF_OFFSET >> 2));
    for (unsigned i = 0; i < 4; ++i) {
        CHECK(ops[k++] == ((NVC5B0_SET_PICTURE_LUMA_OFFSET0 + 4 * i) >> 2));
        CHECK(ops[k++] == ((NVC5B0_SET_PICTURE_CHROMA_OFFSET0 + 4 * i) >> 2));
    }
    CHECK(ops[k++] == (NVC5B0_EXECUTE >> 2));
    CHECK(values[0] == NVC5B0_SET_APPLICATION_ID_ID_VP9);
    CHECK(values[1] == (NVC5B0_SET_CONTROL_PARAMS_CODEC_TYPE_VP9 | (1U << 4)));
    CHECK(values[2] == (uploadVa >> 8));
    CHECK(values[3] == ((uploadVa + sizeof(NVVideoVp9Upload)) >> 8));
    CHECK(values[4] == VP9_CURR_FRAME_SFC);
    CHECK(values[6] == ((areaVa + lay.probsOffset) >> 8) && values[7] == ((areaVa + lay.countsOffset) >> 8));
    CHECK(values[8] == ((areaVa + lay.segOffset[plan.segRead]) >> 8));
    CHECK(values[9] == ((areaVa + lay.segOffset[plan.segWrite]) >> 8));
    CHECK(values[11] == ((areaVa + lay.mvOffset[plan.mvWrite]) >> 8));
    CHECK(values[12] == ((areaVa + lay.mvOffset[plan.mvRead]) >> 8));
    const unsigned base = 14 + (intraTop ? 1 : 0);
    CHECK(values[base + 6] == ((areaVa + plan.slot * lay.stride) >> 8));
    CHECK(values[base + 7] == ((areaVa + plan.slot * lay.stride + lay.lumaBytes) >> 8));
    CHECK(values[base] == ((areaVa + plan.refSlot[0] * lay.stride) >> 8));
    CHECK(lay.bytes <= kNVVP9MaxSessionBytes);
}

struct ClipResult {
    unsigned frames = 0, adapted = 0, hidden = 0;
};

static void testIvfLoop(Sim &sim,
                        const std::string &name,
                        unsigned sessW,
                        unsigned sessH,
                        unsigned depth,
                        ClipResult &r,
                        bool needCompare = true) {
    const auto packets = readIvf(gData + "/" + name + ".ivf");
    const auto expect = readExpect(gData + "/" + name + ".vp9expect");
    unsigned e = 0;
    for (const auto &pkt : packets) {
        for (auto frame : superframe(pkt)) {
            CHECK(e < expect.size());
            const Line &l = expect[e++];
            if (l.at("showex")) {
                NVVP9Frame f {};
                NVVP9Tracker t = *sim.cur;
                CHECK(nvVP9ParseUncompressed(t, frame.data(), frame.size(), f) && f.showExisting && f.showMapIdx == l.at("idx"));
                continue;
            }
            frame.resize(frame.size() + 64);
            frame.resize(frame.size() - 64);
            auto apple = appleFrom(l, frame, frame.data());
            NVVP9Picture pic {};
            const uint8_t *fptr = nullptr;
            CHECK(nvva::vp9::build(*apple, frame.data(), static_cast<uint32_t>(frame.size()), sessW, sessH, depth, pic, fptr) ==
                  nvva::vp9::Build::Ok);
            CHECK(fptr == frame.data());
            CHECK(sim.admit(pic, frame));
            if (needCompare)
                compareHeader(sim.f, l);
            CHECK(sim.f.padNonZero == 0);
            CHECK(sim.f.compressedBytes > 0 && sim.f.txMode <= kNVVP9TxSelect);
            checkPacking(sim.f, *sim.next, sim.plan, sessW, sessH, depth, l, e % 2 == 0);
            sim.commit();
            if (nvVP9NeedsCounts(sim.f)) {
                static nvdec_vp9EntropyCounts_t counts;
                fillCounts(counts, 40);
                nvVP9EndFrame(*sim.cur, sim.f, counts);
                ++r.adapted;
                CHECK(!memcmp(&sim.cur->ctx[sim.f.contextIdx], &sim.cur->fc, sizeof(NVVP9Probs)));
            }
            if (!sim.f.showFrame)
                ++r.hidden;
            ++r.frames;
        }
    }
    CHECK(e == expect.size());
}

static void testClips() {
    struct Clip {
        const char *name;
        unsigned w, h, depth;
    };
    const Clip clips[] = {{"p0_adapt", 128, 72, 8}, {"p0_parallel", 128, 72, 8}, {"p0_errres", 128, 72, 8},
                          {"p0_lossless", 96, 80, 8}, {"p0_odd", 130, 74, 8},    {"p0_segment", 192, 108, 8},
                          {"p0_tiles", 640, 360, 8},  {"p0_tiles4", 1024, 136, 8}, {"p0_altref", 192, 108, 8},
                          {"p2_10bit", 128, 72, 10}};
    for (const auto &c : clips) {
        Sim sim(c.w, c.h, c.depth, 65);
        ClipResult r;
        testIvfLoop(sim, c.name, c.w, c.h, c.depth, r);
        printf("clip %s: %u frames (%u hidden, %u adapted) ok\n", c.name, r.frames, r.hidden, r.adapted);
        if (!strcmp(c.name, "p0_altref"))
            CHECK(r.hidden > 0);
        if (!strcmp(c.name, "p0_adapt"))
            CHECK(r.adapted > 10);
        if (!strcmp(c.name, "p0_tiles"))
            CHECK(sim.f.tileColsLog2 > 0 || sim.f.tileRowsLog2 > 0);
        if (!strcmp(c.name, "p0_lossless"))
            CHECK(sim.f.lossless);
    }
    Sim sim(128, 80, 8, 65);
    ClipResult a, b;
    testIvfLoop(sim, "p0_size_a", 128, 80, 8, a, false);
    const uint32_t lastW = sim.cur->lastWidth;
    CHECK(lastW == 128);
    testIvfLoop(sim, "p0_size_b", 128, 80, 8, b, false);
    CHECK(sim.cur->lastWidth == 96 && sim.cur->lastHeight == 80);
    for (unsigned i = 0; i < kNVVP9Refs; ++i)
        CHECK(sim.cur->refWidth[i] == 96 && sim.cur->refHeight[i] == 80);
    printf("clip size change (128x72 -> 96x80 in one session): %u + %u frames ok\n", a.frames, b.frames);
}

static void testBoolDecoder() {
    BoolEnc e;
    std::vector<std::pair<unsigned, unsigned>> syms;
    e.write(0, 128);
    for (int i = 0; i < 5000; ++i) {
        const unsigned p = 1 + rnd() % 255, bit = (rnd() % 256) >= p ? 1 : 0;
        syms.push_back({bit, p});
        e.write(bit, p);
    }
    const auto bytes = e.finish();
    NVVP9Bool d(bytes.data(), bytes.size());
    CHECK(d.init(bytes.size()) && d.read(128) == 0);
    for (auto &s : syms)
        CHECK(d.read(s.second) == s.first);
    bool nz = true;
    d.padding(nz);
    CHECK(!nz && d.ok());
    NVVP9Bool tiny(bytes.data(), 1);
    CHECK(tiny.init(1));
    for (int i = 0; i < 100; ++i)
        tiny.read(100);
    CHECK(tiny.ok());
    NVVP9Bool empty(bytes.data(), 0);
    CHECK(!empty.init(0));
    NVVP9Bits bits(bytes.data(), 2);
    bits.read(16);
    CHECK(bits.ok());
    bits.bit();
    CHECK(!bits.ok());
    printf("bool decoder and bit reader: ok\n");
}

static void testInvRemap() {
    CHECK(nvVP9InvRemap(5, 128) == 164);
    CHECK(nvVP9InvRemap(5, 200) == 164);
    CHECK(nvVP9InvRemap(0, 128) == 124);
    for (int p = 1; p <= 255; ++p)
        for (int d = 0; d < 256; ++d) {
            const int r = nvVP9InvRemap(d, p);
            CHECK(r >= 1 && r <= 255);
        }
    Sim sim(128, 72, 8);
    CompOpts o;
    o.txMode = 1;
    for (int d : {5, 20, 40, 64, 100, 128, 129, 200, 254}) {
        o.firstDelta = d;
        Hdr h;
        auto b = build(h, o, 128, 72, 8);
        CHECK(sim.admit(b.pic, b.frame));
        CHECK(sim.f.padNonZero == 0 && sim.f.txMode == 1);
        CHECK(sim.next->fc.coef[0][0][0][0][0][0] == nvVP9InvRemap(d, default_coef_probs[0][0][0][0][0][0]));
        CHECK(!memcmp(&sim.next->ctx[0], &sim.cur->ctx[0], sizeof(NVVP9Probs)) || sim.f.refreshContext);
    }
    printf("inv_remap_prob and term_subexp: ok\n");
}

static uint8_t refMerge(int pre, uint64_t c0, uint64_t c1, unsigned sat, unsigned maxf) {
    const uint64_t den = c0 + c1;
    int prob = 128;
    if (den) {
        uint64_t q = (256 * c0 + (den >> 1)) / den;
        prob = q < 1 ? 1 : q > 255 ? 255 : static_cast<int>(q);
    }
    const unsigned count = den < sat ? static_cast<unsigned>(den) : sat;
    const unsigned factor = maxf * count / sat;
    return static_cast<uint8_t>((pre * (256 - factor) + prob * factor + 128) >> 8);
}

static void testAdaptation() {
    CHECK(nvVP9MergeProb(128, 10, 90, 20, 128) == 77);
    CHECK(nvVP9MergeProb(128, 0, 0, 20, 128) == 128);
    CHECK(nvVP9MergeProb(200, 3, 1, 20, 128) == 199);
    CHECK(nvVP9MergeProb(50, 1000, 1, 24, 112) == 140);
    CHECK(nvVP9MergeProb(255, 0, 5, 20, 128) == 223);
    CHECK(nvVP9MergeProb(1, 5, 0, 20, 128) == 33);
    uint8_t part[3] = {128, 128, 128};
    const uint32_t pc[4] = {10, 20, 30, 40};
    nvVP9AdaptTree(kNVVP9PartitionTree, part, pc);
    CHECK(part[0] == 77 && part[1] == 93 && part[2] == 119);

    for (int round = 0; round < 40; ++round) {
        auto st = std::unique_ptr<NVVP9Tracker>(new NVVP9Tracker);
        st->reset();
        NVVP9Probs *pre = &st->ctx[1];
        for (size_t i = 0; i < sizeof(NVVP9Probs); ++i) {
            uint8_t *p = reinterpret_cast<uint8_t *>(pre) + i;
            *p = static_cast<uint8_t>(1 + rnd() % 255);
        }
        st->fc = *pre;
        NVVP9Frame f {};
        f.contextIdx = 1;
        f.frameIsIntra = round % 3 == 0;
        f.lastFrameType = round % 2 ? kNVVP9Key : kNVVP9NonKey;
        f.txMode = round % 4 == 1 ? kNVVP9TxSelect : kNVVP9Allow32x32;
        f.interpFilter = round % 5 == 2 ? kNVVP9Switchable : kNVVP9EightTap;
        f.allowHp = round % 2;
        auto counts = std::unique_ptr<nvdec_vp9EntropyCounts_t>(new nvdec_vp9EntropyCounts_t);
        fillCounts(*counts, round % 2 ? 4 : 400);
        if (f.frameIsIntra) {
            for (unsigned i = 0; i < 2; ++i)
                st->fc.tx8[i][0] = static_cast<uint8_t>(1 + rnd() % 255);
            st->fc.skip[1] = 77;
        }
        const NVVP9Probs fcBefore = st->fc, preCopy = *pre;
        nvVP9EndFrame(*st, f, *counts);
        const NVVP9Probs &got = st->ctx[1];
        CHECK(!memcmp(&got, &st->fc, sizeof(got)));
        const unsigned uf = f.frameIsIntra ? 112 : f.lastFrameType == kNVVP9Key ? 128 : 112;
        for (int t = 0; t < 4; ++t) {
            const unsigned(*cc)[2][6][6][4] = t == 0 ? counts->countCoeffs : t == 1 ? counts->countCoeffs8x8
                                              : t == 2 ? counts->countCoeffs16x16 : counts->countCoeffs32x32;
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    for (int k = 0; k < 6; ++k)
                        for (int l = 0; l < (k ? 6 : 3); ++l) {
                            const unsigned *n = cc[i][j][k][l];
                            const uint8_t *pp = preCopy.coef[t][i][j][k][l];
                            const unsigned eob = counts->countEobs[t][i][j][k][l];
                            CHECK(got.coef[t][i][j][k][l][0] == refMerge(pp[0], n[3], eob - n[3], 24, uf));
                            CHECK(got.coef[t][i][j][k][l][1] == refMerge(pp[1], n[0], n[1] + n[2], 24, uf));
                            CHECK(got.coef[t][i][j][k][l][2] == refMerge(pp[2], n[1], n[2], 24, uf));
                        }
        }
        if (f.frameIsIntra) {
            CHECK(!memcmp(got.skip, fcBefore.skip, 3) && !memcmp(got.tx8, fcBefore.tx8, sizeof(got.tx8)));
            CHECK(!memcmp(got.yMode, preCopy.yMode, sizeof(got.yMode)) && !memcmp(got.mvJoint, preCopy.mvJoint, 3));
        } else {
            for (int i = 0; i < 3; ++i)
                CHECK(got.skip[i] == refMerge(preCopy.skip[i], counts->mbskip_count[i][0], counts->mbskip_count[i][1], 20, 128));
            for (int i = 0; i < 4; ++i)
                CHECK(got.isInter[i] == refMerge(preCopy.isInter[i], counts->intra_inter_count[i][0], counts->intra_inter_count[i][1], 20, 128));
            for (int i = 0; i < 16; ++i) {
                const unsigned *c = counts->partition_counts[i];
                CHECK(got.partition[i][0] == refMerge(preCopy.partition[i][0], c[0], c[1] + c[2] + c[3], 20, 128));
                CHECK(got.partition[i][1] == refMerge(preCopy.partition[i][1], c[1], c[2] + c[3], 20, 128));
                CHECK(got.partition[i][2] == refMerge(preCopy.partition[i][2], c[2], c[3], 20, 128));
            }
            for (int i = 0; i < 7; ++i) {
                const unsigned(*c)[2] = counts->inter_mode_counts[i];
                CHECK(got.interMode[i][0] == refMerge(preCopy.interMode[i][0], c[0][0], c[1][0] + c[2][0] + c[2][1], 20, 128));
                CHECK(got.interMode[i][1] == refMerge(preCopy.interMode[i][1], c[1][0], c[2][0] + c[2][1], 20, 128));
                CHECK(got.interMode[i][2] == refMerge(preCopy.interMode[i][2], c[2][0], c[2][1], 20, 128));
            }
            const auto &m = counts->nmvcount;
            CHECK(got.mvJoint[0] == refMerge(preCopy.mvJoint[0], m.joints[0], m.joints[1] + m.joints[2] + m.joints[3], 20, 128));
            for (int i = 0; i < 2; ++i) {
                CHECK(got.mvSign[i] == refMerge(preCopy.mvSign[i], m.sign[i][0], m.sign[i][1], 20, 128));
                CHECK(got.mvClass0Bit[i] == refMerge(preCopy.mvClass0Bit[i], m.class0[i][0], m.class0[i][1], 20, 128));
                if (f.allowHp)
                    CHECK(got.mvHp[i] == refMerge(preCopy.mvHp[i], m.hp[i][0], m.hp[i][1], 20, 128));
                else
                    CHECK(got.mvHp[i] == preCopy.mvHp[i]);
            }
            if (f.interpFilter == kNVVP9Switchable)
                for (int i = 0; i < 4; ++i) {
                    const unsigned *c = counts->switchable_interp_counts[i];
                    CHECK(got.interpFilter[i][0] == refMerge(preCopy.interpFilter[i][0], c[0], c[1] + c[2], 20, 128));
                    CHECK(got.interpFilter[i][1] == refMerge(preCopy.interpFilter[i][1], c[1], c[2], 20, 128));
                }
            else
                CHECK(!memcmp(got.interpFilter, preCopy.interpFilter, sizeof(got.interpFilter)));
            if (f.txMode != kNVVP9TxSelect)
                CHECK(!memcmp(got.tx16, preCopy.tx16, sizeof(got.tx16)));
        }
    }
    printf("backward adaptation against the reference computation: ok\n");
}

static void testContexts() {
    Sim sim(128, 72, 8);
    CompOpts o;
    o.txMode = 1;
    o.firstDelta = 20;
    {
        Hdr h;
        h.refreshCtx = 1;
        h.parallel = 1;
        auto b = build(h, o, 128, 72, 8);
        CHECK(sim.admit(b.pic, b.frame));
        for (int i = 0; i < 4; ++i)
            CHECK(sim.next->ctx[i].coef[0][0][0][0][0][0] == default_coef_probs[0][0][0][0][0][0] || i == 0);
        CHECK(sim.next->ctx[0].coef[0][0][0][0][0][0] == sim.next->fc.coef[0][0][0][0][0][0]);
        CHECK(sim.next->ctx[1].coef[0][0][0][0][0][0] == default_coef_probs[0][0][0][0][0][0]);
        CHECK(sim.next->fc.coef[0][0][0][0][0][0] != default_coef_probs[0][0][0][0][0][0]);
        sim.commit();
    }
    {
        CompOpts n;
        Hdr h;
        h.frameType = 1;
        h.refresh = 2;
        h.sizeFromRef = 0;
        h.parallel = 0;
        h.refreshCtx = 1;
        h.ctxIdx = 2;
        auto b = build(h, n, 128, 72, 8);
        b.pic.width = 128;
        b.pic.height = 72;
        CHECK(sim.admit(b.pic, b.frame));
        CHECK(sim.f.contextIdx == 2 && sim.f.padNonZero == 0);
        CHECK(!memcmp(&sim.next->fc, &sim.cur->ctx[2], sizeof(NVVP9Probs)));
        CHECK(!memcmp(&sim.next->ctx[2], &sim.cur->ctx[2], sizeof(NVVP9Probs)));
        CHECK(nvVP9NeedsCounts(sim.f));
        sim.commit();
        static nvdec_vp9EntropyCounts_t counts;
        fillCounts(counts, 100);
        nvVP9EndFrame(*sim.cur, sim.f, counts);
        CHECK(!memcmp(&sim.cur->ctx[2], &sim.cur->fc, sizeof(NVVP9Probs)));
        CHECK(memcmp(&sim.cur->ctx[2], &sim.cur->ctx[1], sizeof(NVVP9Probs)));
    }
    {
        CompOpts n;
        Hdr h;
        h.frameType = 1;
        h.refresh = 4;
        h.sizeFromRef = 1;
        h.parallel = 1;
        h.refreshCtx = 1;
        h.ctxIdx = 3;
        auto b = build(h, n, 128, 72, 8);
        b.pic.width = 128;
        b.pic.height = 72;
        CHECK(sim.admit(b.pic, b.frame));
        CHECK(!nvVP9NeedsCounts(sim.f));
        CHECK(!memcmp(&sim.next->ctx[3], &sim.next->fc, sizeof(NVVP9Probs)));
        sim.commit();
    }
    {
        CompOpts n;
        Hdr h;
        h.frameType = 1;
        h.refresh = 8;
        h.sizeFromRef = 2;
        h.er = 1;
        h.ctxIdx = 1;
        auto b = build(h, n, 128, 72, 8);
        b.pic.width = 128;
        b.pic.height = 72;
        CHECK(sim.admit(b.pic, b.frame));
        CHECK(sim.f.errorResilient && sim.f.parallel && !sim.f.refreshContext && sim.f.contextIdx == 0);
        for (int i = 0; i < 4; ++i)
            CHECK(!memcmp(&sim.next->ctx[i], &sim.next->ctx[0], sizeof(NVVP9Probs)));
        NVVP9Probs defaults;
        defaults.setDefaults();
        CHECK(!memcmp(&sim.next->ctx[3], &defaults, sizeof(defaults)));
        CHECK(sim.next->lfDeltaEnabled && sim.next->lfRefDeltas[0] == 1 && sim.next->lfRefDeltas[2] == -1);
        sim.commit();
    }
    {
        Sim s2(128, 72, 8);
        Hdr k;
        CompOpts none;
        auto kb = build(k, none, 128, 72, 8);
        CHECK(s2.admit(kb.pic, kb.frame));
        s2.commit();
        CompOpts mod;
        mod.txMode = 1;
        mod.firstDelta = 30;
        Hdr p;
        p.frameType = 1;
        p.refresh = 1;
        p.sizeFromRef = 0;
        p.parallel = 1;
        p.refreshCtx = 1;
        p.ctxIdx = 1;
        auto pb = build(p, mod, 128, 72, 8);
        pb.pic.width = 128;
        pb.pic.height = 72;
        CHECK(s2.admit(pb.pic, pb.frame));
        CHECK(!memcmp(&s2.next->ctx[1], &s2.next->fc, sizeof(NVVP9Probs)));
        s2.commit();
        Hdr io;
        io.frameType = 1;
        io.show = 0;
        io.intraOnly = 1;
        io.refresh = 0x10;
        io.reset = 2;
        io.ctxIdx = 1;
        io.w = 128;
        io.h = 72;
        auto ib = build(io, none, 128, 72, 8);
        CHECK(s2.admit(ib.pic, ib.frame));
        CHECK(s2.f.intraOnly && s2.f.frameIsIntra && s2.f.bitDepth == 8 && s2.f.contextIdx == 0);
        NVVP9Probs defaults;
        defaults.setDefaults();
        CHECK(!memcmp(&s2.next->ctx[1], &defaults, sizeof(defaults)));
        CHECK(memcmp(&s2.cur->ctx[1], &defaults, sizeof(defaults)));
        s2.commit();
        io.reset = 0;
        io.refresh = 0x20;
        auto ib2 = build(io, none, 128, 72, 8);
        CHECK(s2.admit(ib2.pic, ib2.frame));
        CHECK(!memcmp(&s2.next->ctx[1], &s2.cur->ctx[1], sizeof(NVVP9Probs)));
        CHECK(!memcmp(&s2.next->fc, &s2.cur->ctx[0], sizeof(NVVP9Probs)));
    }
    printf("probability context save/restore/reset rules: ok\n");
}

static void testSyntheticHeaders() {
    {
        Sim sim(640, 360, 8);
        Hdr k;
        k.w = 640;
        k.h = 360;
        k.lfDelta = 1;
        k.lfUpdate = 1;
        k.lfRefUpd[1] = 1;
        k.lfRefVal[1] = -7;
        k.lfModeUpd[0] = 1;
        k.lfModeVal[0] = 5;
        k.dq[0] = -3;
        k.dq[2] = 9;
        k.baseQ = 99;
        k.seg = 1;
        k.segMap = 1;
        k.segTemporal = 0;
        k.segTree[0] = 10;
        k.segTree[6] = 200;
        k.segData = 1;
        k.segAbs = 1;
        k.segEnable[2][0] = 1;
        k.segValue[2][0] = -100;
        k.segEnable[5][1] = 1;
        k.segValue[5][1] = 31;
        k.segEnable[7][2] = 1;
        k.segValue[7][2] = 3;
        k.segEnable[1][3] = 1;
        k.tileColInc = 1;
        k.tileRowsBits = 2;
        CompOpts o;
        o.txMode = 4;
        auto b = build(k, o, 640, 360, 8);
        CHECK(sim.admit(b.pic, b.frame));
        const auto &f = sim.f;
        CHECK(f.padNonZero == 0 && f.txMode == kNVVP9TxSelect && f.baseQ == 99 && f.deltaQYDc == -3 && f.deltaQUvAc == 9);
        CHECK(!f.lossless && f.tileColsLog2 == 1 && f.tileRowsLog2 == 2);
        CHECK(f.segEnabled && f.segUpdateMap && !f.segTemporal && f.segTreeProbs[0] == 10 && f.segTreeProbs[1] == 255 &&
              f.segTreeProbs[6] == 200 && f.segPredProbs[0] == 255);
        const auto &n = *sim.next;
        CHECK(n.segAbsDelta == 1 && n.segFeatureEnabled[2][0] && n.segFeatureData[2][0] == -100 && n.segFeatureData[5][1] == 31 &&
              n.segFeatureData[7][2] == 3 && n.segFeatureEnabled[1][3] && !n.segFeatureEnabled[0][0]);
        CHECK(n.lfRefDeltas[0] == 1 && n.lfRefDeltas[1] == -7 && n.lfRefDeltas[2] == -1 && n.lfModeDeltas[0] == 5);
        uint16_t tiles[2 * kNVVP9MaxTileCols * kNVVP9MaxTileRows] = {};
        CHECK(nvVP9TileSizes(f, tiles) == 8);
        unsigned wsum = 0, hsum = 0;
        for (unsigned i = 0; i < 2; ++i)
            wsum += tiles[2 * i];
        for (unsigned i = 0; i < 4; ++i)
            hsum += tiles[2 * (2 * i) + 1];
        CHECK(wsum == 10 && hsum == 6);
        sim.commit();
        Hdr p;
        p.frameType = 1;
        p.refresh = 1;
        p.sizeFromRef = 0;
        p.w = 640;
        p.h = 360;
        p.lfDelta = 1;
        p.seg = 1;
        p.segMap = 0;
        CompOpts n2;
        auto pb = build(p, n2, 640, 360, 8);
        pb.pic.width = 640;
        pb.pic.height = 360;
        CHECK(sim.admit(pb.pic, pb.frame));
        CHECK(sim.next->segFeatureData[2][0] == -100 && sim.next->lfRefDeltas[1] == -7 && sim.next->segAbsDelta == 1);
        CHECK(sim.f.segEnabled && !sim.f.segUpdateMap && !sim.plan.clearSeg);
    }
    {
        Sim sim(128, 72, 8);
        Hdr k;
        CompOpts none;
        auto kb = build(k, none, 128, 72, 8);
        CHECK(sim.admit(kb.pic, kb.frame));
        CHECK(sim.plan.clearSeg && sim.plan.resolutionChange && sim.plan.slot < kNVVP9Slots);
        sim.commit();
        Hdr p;
        p.frameType = 1;
        p.refresh = 1;
        p.sizeFromRef = 1;
        p.bias[2] = 1;
        p.refIdx[0] = 3;
        p.refIdx[1] = 4;
        p.refIdx[2] = 5;
        p.hp = 1;
        p.switchable = 0;
        p.literal = 2;
        CompOpts comp;
        comp.compound = true;
        comp.select = true;
        comp.allowHp = true;
        auto pb = build(p, comp, 128, 72, 8);
        pb.pic.width = 128;
        pb.pic.height = 72;
        CHECK(sim.admit(pb.pic, pb.frame));
        CHECK(sim.f.refMode == kNVVP9ModeSelect && sim.f.compFixedRef == 3 && sim.f.compVarRef[0] == 1 && sim.f.compVarRef[1] == 2);
        CHECK(sim.f.interpFilter == kNVVP9Sharp && sim.f.allowHp && sim.f.padNonZero == 0);
        CHECK(!sim.plan.clearSeg && !sim.plan.resolutionChange && sim.plan.prevShow && sim.plan.prevKey);
        CHECK(sim.plan.refSlot[0] == sim.cur->refSlot[3]);
        sim.commit();
        Hdr q = p;
        q.bias[0] = 1;
        q.bias[1] = 0;
        q.bias[2] = 1;
        comp.select = false;
        auto qb = build(q, comp, 128, 72, 8);
        qb.pic.width = 128;
        qb.pic.height = 72;
        CHECK(sim.admit(qb.pic, qb.frame));
        CHECK(sim.f.refMode == kNVVP9Compound && sim.f.compFixedRef == 2 && sim.f.compVarRef[0] == 1 && sim.f.compVarRef[1] == 3);
        CHECK(!sim.plan.prevKey);
    }
    {
        Sim sim(128, 72, 10);
        Hdr k;
        k.profile = 2;
        k.high = 0;
        CompOpts none;
        auto kb = build(k, none, 128, 72, 10);
        CHECK(sim.admit(kb.pic, kb.frame) && sim.f.bitDepth == 10);
        Hdr k12 = k;
        k12.high = 1;
        auto b12 = build(k12, none, 128, 72, 12);
        CHECK(!sim.admit(b12.pic, b12.frame));
        b12.pic.bitDepth = 10;
        CHECK(!sim.admit(b12.pic, b12.frame));
        Hdr p1;
        p1.profile = 1;
        auto b1 = build(p1, none, 128, 72, 8);
        b1.pic.profile = 1;
        CHECK(!sim.admit(b1.pic, b1.frame));
    }
    printf("synthetic headers (tiles, segmentation, loop filter deltas, compound, profiles): ok\n");
}

static void testKernelValidation() {
    CompOpts none;
    Hdr k;
    k.w = 200;
    k.h = 100;
    Hdr base = k;
    int rejected = 0;
    auto expectReject = [&](const char *what, Built b, std::vector<uint8_t> *frame = nullptr, Sim *use = nullptr) {
        Sim local(256, 128, 8, 65);
        Sim &sim = use ? *use : local;
        std::vector<uint8_t> fr = frame ? *frame : b.frame;
        const bool ok = sim.admit(b.pic, fr);
        if (ok) {
            fprintf(stderr, "not rejected: %s\n", what);
            exit(1);
        }
        ++rejected;
    };
    {
        Sim good(256, 128, 8, 65);
        Built b = build(base, none, 256, 128, 8);
        CHECK(good.admit(b.pic, b.frame));
    }
    auto mut = [&](auto fn) {
        Built b = build(base, none, 256, 128, 8);
        fn(b);
        return b;
    };
    expectReject("session width zero", mut([](Built &b) { b.pic.sessionWidth = 0; }));
    expectReject("session too large", mut([](Built &b) { b.pic.sessionWidth = 8193; }));
    expectReject("session smaller than frame", mut([](Built &b) { b.pic.sessionWidth = 100; }));
    expectReject("session height mismatch", mut([](Built &b) { b.pic.sessionHeight = 127; }));
    expectReject("width zero", mut([](Built &b) { b.pic.width = 0; }));
    expectReject("width mismatch", mut([](Built &b) { b.pic.width = 201; }));
    expectReject("height mismatch", mut([](Built &b) { b.pic.height = 99; }));
    expectReject("width huge", mut([](Built &b) { b.pic.width = 9000; }));
    expectReject("profile 1", mut([](Built &b) { b.pic.profile = 1; }));
    expectReject("profile 3", mut([](Built &b) { b.pic.profile = 3; }));
    expectReject("profile 4", mut([](Built &b) { b.pic.profile = 4; }));
    expectReject("bit depth 12", mut([](Built &b) { b.pic.bitDepth = 12; }));
    expectReject("bit depth 10 with profile 0", mut([](Built &b) { b.pic.bitDepth = 10; }));
    expectReject("frame type 2", mut([](Built &b) { b.pic.frameType = 2; }));
    expectReject("frame type mismatch", mut([](Built &b) { b.pic.frameType = 1; }));
    expectReject("show frame 2", mut([](Built &b) { b.pic.showFrame = 2; }));
    expectReject("show frame mismatch", mut([](Built &b) { b.pic.showFrame = 0; }));
    expectReject("error resilient mismatch", mut([](Built &b) { b.pic.errorResilient = 1; }));
    expectReject("intra only on key", mut([](Built &b) { b.pic.intraOnly = 1; }));
    expectReject("refresh mismatch", mut([](Built &b) { b.pic.refreshFlags = 1; }));
    expectReject("ref idx on key frame", mut([](Built &b) { b.pic.refIdx[0] = 1; }));
    expectReject("ref idx 8", mut([](Built &b) { b.pic.refIdx[2] = 8; }));
    expectReject("reserved0", mut([](Built &b) { b.pic.reserved0 = 1; }));
    expectReject("reserved1", mut([](Built &b) { b.pic.reserved1 = 1; }));
    for (unsigned i = 0; i < 8; ++i)
        expectReject("reserved word", mut([i](Built &b) { b.pic.reserved[i] = 1; }));
    expectReject("uncompressed size zero", mut([](Built &b) { b.pic.uncompressedBytes = 0; }));
    expectReject("uncompressed size off by one", mut([](Built &b) { b.pic.uncompressedBytes += 1; }));
    expectReject("compressed size zero", mut([](Built &b) { b.pic.compressedBytes = 0; }));
    expectReject("compressed size off by one", mut([](Built &b) { b.pic.compressedBytes += 1; }));
    expectReject("compressed size to the end", mut([](Built &b) { b.pic.compressedBytes = b.pic.frameBytes; }));
    expectReject("frame bytes short", mut([](Built &b) { b.pic.frameBytes -= 1; }));
    expectReject("frame bytes over limit", mut([](Built &b) { b.pic.frameBytes = kNVVP9MaxStream + 1; }));
    expectReject("frame bytes zero", mut([](Built &b) { b.pic.frameBytes = 0; }));
    {
        Built b = build(base, none, 256, 128, 8);
        std::vector<uint8_t> f = b.frame;
        f[0] &= 0x3f;
        expectReject("frame marker", b, &f);
        f = b.frame;
        f[1] ^= 0x01;
        f[2] ^= 0x80;
        expectReject("sync code", b, &f);
        f = b.frame;
        f[0] |= 0x08;
        expectReject("show_existing_frame", b, &f);
        f = b.frame;
        f.resize(b.pic.uncompressedBytes + b.pic.compressedBytes);
        Built t = b;
        t.pic.frameBytes = static_cast<uint32_t>(f.size());
        expectReject("no tile data", t, &f);
        f = b.frame;
        f[b.pic.uncompressedBytes] = 0xff;
        f[b.pic.uncompressedBytes + 1] = 0xff;
        f[b.pic.uncompressedBytes + 2] = 0xff;
        {
            Hdr h2 = base;
            h2.tileColInc = 1;
            h2.w = 640;
            h2.h = 72;
            Built tb = build(h2, none, 640, 128, 8);
            std::vector<uint8_t> g = tb.frame;
            const size_t tileStart = tb.pic.uncompressedBytes + tb.pic.compressedBytes;
            g[tileStart] = 0x7f;
            Sim s640(640, 128, 8, 65);
            expectReject("tile size beyond the frame", tb, &g, &s640);
            g = tb.frame;
            g[tileStart] = g[tileStart + 1] = g[tileStart + 2] = g[tileStart + 3] = 0;
            Sim s640b(640, 128, 8, 65);
            expectReject("tile size zero", tb, &g, &s640b);
            g = tb.frame;
            g.resize(tileStart + 3);
            Built tb2 = tb;
            tb2.pic.frameBytes = static_cast<uint32_t>(g.size());
            Sim s640c(640, 128, 8, 65);
            expectReject("truncated tile marker", tb2, &g, &s640c);
            Sim s640d(640, 128, 8, 65);
            CHECK(s640d.admit(tb.pic, tb.frame));
        }
    }
    {
        Sim small(256, 128, 8, 65);
        Hdr tiny = base;
        tiny.w = 64;
        tiny.h = 64;
        Built t = build(tiny, none, 256, 128, 8);
        expectReject("64x64 on the minimum 65 engine", t, nullptr, &small);
        Hdr one = base;
        one.w = 1;
        one.h = 1;
        Built o = build(one, none, 256, 128, 8);
        Sim s8(256, 128, 8, 8);
        expectReject("1x1 frame", o, nullptr, &s8);
    }
    {
        Hdr inter;
        inter.frameType = 1;
        inter.sizeFromRef = 0;
        Built b = build(inter, none, 256, 128, 8);
        b.pic.width = 200;
        b.pic.height = 100;
        expectReject("inter frame first in the session", b);
        Sim sim(640, 360, 8, 65);
        Hdr io;
        io.frameType = 1;
        io.show = 0;
        io.intraOnly = 1;
        io.refresh = 0x01;
        io.w = 640;
        io.h = 360;
        Built ib = build(io, none, 640, 360, 8);
        CHECK(sim.admit(ib.pic, ib.frame));
        sim.commit();
        Hdr ref;
        ref.frameType = 1;
        ref.sizeFromRef = 0;
        ref.refIdx[0] = 0;
        ref.refIdx[1] = 1;
        ref.refIdx[2] = 2;
        Built rb = build(ref, none, 640, 360, 8);
        rb.pic.width = 640;
        rb.pic.height = 360;
        expectReject("reference slot never written", rb, nullptr, &sim);
        Hdr scaled;
        scaled.frameType = 1;
        scaled.refIdx[0] = scaled.refIdx[1] = scaled.refIdx[2] = 0;
        scaled.w = 64;
        scaled.h = 360;
        Built sb = build(scaled, none, 640, 360, 8);
        expectReject("reference more than 2x larger", sb, nullptr, &sim);
        scaled.w = 640;
        scaled.h = 360;
        Built okb = build(scaled, none, 640, 360, 8);
        CHECK(sim.admit(okb.pic, okb.frame));
        Hdr dim = scaled;
        dim.w = 641;
        Built db = build(dim, none, 640, 360, 8);
        expectReject("frame larger than the session", db, nullptr, &sim);
    }
    {
        Sim sim(256, 128, 8, 65);
        Built b = build(base, none, 256, 128, 8);
        CHECK(sim.admit(b.pic, b.frame));
        sim.commit();
        Built wrongSession = b;
        wrongSession.pic.sessionWidth = 128;
        expectReject("session change", wrongSession, nullptr, &sim);
        Built depth = b;
        depth.pic.bitDepth = 10;
        depth.pic.profile = 2;
        expectReject("bit depth change", depth, nullptr, &sim);
    }
    printf("kernel validation: %d malformed VP9 requests rejected\n", rejected);
}

static void testAppleMapping() {
    CompOpts none;
    Hdr h;
    h.w = 100;
    h.h = 60;
    auto b = build(h, none, 128, 64, 8);
    std::vector<uint8_t> stream(0x1000, 0);
    std::unique_ptr<nvva::avd::Vp9Picture> a(static_cast<nvva::avd::Vp9Picture *>(calloc(1, sizeof(nvva::avd::Vp9Picture))));
    memcpy(stream.data() + 0x40, b.frame.data(), b.frame.size());
    a->frame = stream.data() + 0x40;
    a->frameSize = static_cast<uint32_t>(b.frame.size());
    uint8_t *x = a->hdr;
    const uint32_t w = 100, hh = 60;
    memcpy(x + nvva::vp9::hdrWidth, &w, 4);
    memcpy(x + nvva::vp9::hdrHeight, &hh, 4);
    x[nvva::vp9::hdrRefresh] = 0xff;
    x[nvva::vp9::hdrShowFrame] = 1;
    x[nvva::vp9::hdrProfile] = 0;
    x[nvva::vp9::hdrBitDepth] = 8;
    x[nvva::vp9::hdrUncompressedSize] = static_cast<uint8_t>(b.pic.uncompressedBytes);
    const uint16_t cs = static_cast<uint16_t>(b.pic.compressedBytes);
    memcpy(x + nvva::vp9::hdrCompressedSize, &cs, 2);
    NVVP9Picture out {};
    const uint8_t *frame = nullptr;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::Ok);
    CHECK(frame == stream.data() + 0x40 && out.width == 100 && out.height == 60 && out.frameBytes == a->frameSize);
    CHECK(out.sessionWidth == 128 && out.refreshFlags == 0xff && !out.refIdx[0]);
    x[nvva::vp9::hdrIntraOnly] = 236;
    x[nvva::vp9::hdrRefresh] = 3;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::Ok);
    CHECK(!out.intraOnly && out.refreshFlags == 0xff);
    x[nvva::vp9::hdrIntraOnly] = 0;
    x[nvva::vp9::hdrRefresh] = 0xff;
    NVVP9Tracker t;
    t.reset();
    NVVP9Tracker n;
    NVVP9Frame f {};
    NVVP9Plan plan {};
    uint32_t tile = 0;
    std::vector<uint8_t> copy(stream.begin() + 0x40, stream.begin() + 0x40 + a->frameSize);
    CHECK(nvVP9Admit(out, copy.data(), a->frameSize, t, n, {128, 64, 8, 8}, f, plan, tile));
    x[nvva::vp9::hdrShowExisting] = 1;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::ShowExisting);
    x[nvva::vp9::hdrShowExisting] = 0;
    a->frame = stream.data() + 0xff8;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::Invalid);
    a->frame = stream.data() - 1;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::Invalid);
    a->frame = nullptr;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::Invalid);
    a->frame = stream.data() + 0x40;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 64, 64, 8, out, frame) == nvva::vp9::Build::Invalid);
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 10, out, frame) == nvva::vp9::Build::Invalid);
    a->frameSize = 0;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::Invalid);
    a->frameSize = static_cast<uint32_t>(b.frame.size());
    x[nvva::vp9::hdrFrameType] = 1;
    x[nvva::vp9::hdrRefIdx] = 3;
    x[nvva::vp9::hdrRefIdx + 1] = 4;
    x[nvva::vp9::hdrRefIdx + 2] = 5;
    x[nvva::vp9::hdrRefresh] = 2;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::Ok);
    CHECK(out.refIdx[0] == 3 && out.refIdx[1] == 4 && out.refIdx[2] == 5);
    x[nvva::vp9::hdrIntraOnly] = 1;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::Ok);
    CHECK(!out.intraOnly && out.refIdx[0] == 3 && out.refreshFlags == 2);
    x[nvva::vp9::hdrShowFrame] = 0;
    CHECK(nvva::vp9::build(*a, stream.data(), 0x1000, 128, 64, 8, out, frame) == nvva::vp9::Build::Ok && !out.refIdx[0]);
    printf("Apple Picture to kernel request mapping: ok\n");
}

static void testLayoutAndExtension() {
    NVVP9Layout l {};
    CHECK(l.derive(3840, 2160, 10, true) && l.alignedW == 3840 && l.alignedH == 2176 && l.pitch == 7680);
    CHECK(l.bytes > l.dpbBytes && l.probsOffset == l.dpbBytes && l.countsOffset > l.probsOffset);
    CHECK(l.segOffset[0] > l.countsOffset && l.mvOffset[1] > l.mvOffset[0] && l.intraOffset > l.filterOffset);
    CHECK(!(l.probsOffset & 4095) && !(l.countsOffset & 4095) && !(l.segOffset[1] & 4095) && !(l.mvOffset[0] & 4095) &&
          !(l.filterOffset & 4095) && !(l.fltAbove & 255) && !(l.fltBsd & 255));
    CHECK(l.mvBytes == (3840 / 64) * (2176 / 64) * 1024);
    CHECK(l.derive(4096, 4096, 10, true) && l.bytes <= kNVVP9MaxSessionBytes);
    CHECK(l.derive(4096, 4096, 8, false) && l.bytes < kNVVP9MaxSessionBytes);
    CHECK(!l.derive(0, 64, 8, false) && !l.derive(64, 4097, 8, false) && !l.derive(64, 64, 12, false));
    NVVP9Layout turing {}, ada {};
    CHECK(turing.derive(1920, 1080, 8, false) && ada.derive(1920, 1080, 8, true) && !turing.intraBytes && ada.intraBytes);
    CHECK(turing.bytes <= ada.bytes);

    for (unsigned kind = 0; kind < 3; ++kind) {
        std::vector<int> seen(1024, 0);
        for (unsigned y = 0; y < 16; ++y)
            for (unsigned x = 0; x < 64; ++x) {
                const size_t o = nvVP9GobOffset(kind, x, y, 128);
                CHECK(o < 1024);
                seen[o]++;
            }
        for (int v : seen)
            CHECK(v == 1);
        CHECK(nvVP9GobOffset(kind, 64, 0, 128) == 1024 && nvVP9GobOffset(kind, 0, 16, 128) == 128 * 16);
    }
    for (unsigned y = 0; y < 32; ++y)
        for (unsigned x = 0; x < 128; ++x) {
            const size_t turing_ref = (x % 16) + (y % 4) * 16 + ((x / 16) % 2) * 64 + ((y / 4) % 2) * 128 +
                                      ((x / 32) % 2) * 256 + ((y / 8) % 2) * 512 + (y / 16) * 256 * 16 + (x / 64) * 1024;
            CHECK(nvVP9GobOffset(0, x, y, 256) == turing_ref);
        }
    CHECK(nvVP9GobKind(false, 1) == 0 && nvVP9GobKind(false, 2) == 0 && nvVP9GobKind(true, 1) == 1 &&
          nvVP9GobKind(true, 2) == 2 && nvVP9GobKind(true, 4) == 0);

    struct Case {
        unsigned kind, w, h, g;
    };
    const Case cases[] = {{1, 1000, 1080, 1}, {2, 500, 540, 2}, {0, 1000, 1080, 1}, {0, 66, 66, 1}, {2, 33, 17, 4},
                          {0, 130, 74, 4},   {0, 64, 64, 1},   {1, 65, 65, 1}};
    for (const auto &c : cases) {
        const unsigned aw = (c.w + 63) & ~63U, ah = (c.h + 63) & ~63U;
        const size_t pitch = static_cast<size_t>(aw) * c.g, size = pitch * ((ah + 15) & ~15U);
        std::vector<uint8_t> plane(size, 0xEE);
        auto pix = [](unsigned x, unsigned y) { return static_cast<uint8_t>((x * 2654435761U ^ y * 40503U) >> 7); };
        for (unsigned y = 0; y < c.h; ++y)
            for (size_t x = 0; x < static_cast<size_t>(c.w) * c.g; ++x)
                plane[nvVP9GobOffset(c.kind, x, y, pitch)] = pix(static_cast<unsigned>(x), y);
        nvVP9ExtendPlane(plane.data(), c.kind, pitch, c.w, c.h, aw, ah, c.g);
        for (unsigned y = 0; y < ah; ++y)
            for (size_t x = 0; x < static_cast<size_t>(aw) * c.g; ++x) {
                const unsigned sy = y < c.h ? y : c.h - 1;
                const size_t sx = x < static_cast<size_t>(c.w) * c.g ? x : static_cast<size_t>(c.w - 1) * c.g + x % c.g;
                CHECK(plane[nvVP9GobOffset(c.kind, x, y, pitch)] == pix(static_cast<unsigned>(sx), sy));
            }
    }
    printf("layout, GOB mapping and reference edge extension: ok\n");
}

static void testRegistry() {
    CHECK(nvVideoImplementedDecodeMask(NVRM_ARCH_TURING, 0xc4b0) & kNVVideoCodecVP9);
    CHECK(nvVideoImplementedDecodeMask(NVRM_ARCH_ADA, 0xc9b0) & kNVVideoCodecVP9);
    CHECK(!(nvVideoImplementedDecodeMask(NVRM_ARCH_UNSUPPORTED, 0xc4b0) & kNVVideoCodecVP9));
    CHECK(!(nvVideoImplementedDecodeMask(NVRM_ARCH_TURING, 0) & kNVVideoCodecVP9));
    printf("registry: VP9 published on Turing and newer only: ok\n");
}

int main(int argc, char **argv) {
    gData = argc > 1 ? argv[1] : "tests/data";
    testRegistry();
    testBoolDecoder();
    testInvRemap();
    testAdaptation();
    testLayoutAndExtension();
    testContexts();
    testSyntheticHeaders();
    testAppleMapping();
    testKernelValidation();
    testClips();
    printf("vp9 host tests passed\n");
    return 0;
}
