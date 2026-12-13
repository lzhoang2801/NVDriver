#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include <NVGeForce/NVVideoCodecs.hpp>
#include <NVGeForce/NVVideoHEVCDecode.hpp>

#include "hevc_param_parse.hpp"
#include "hevc_test_support.hpp"
#include "nvva_hevc.hpp"

static std::string gData;

struct ExpSlice {
    int first, type, ppsid, addr, lsb, stsps, stidx, rps, strps;
};

struct ExpPic {
    int poc, nal, slices;
    std::vector<int> before, after;
    std::vector<ExpSlice> list;
};

struct Expect {
    std::string name;
    unsigned width = 0, height = 0, depth = 0;
    std::vector<ExpPic> pics;
};

static std::vector<int> parseList(const std::string &s) {
    std::vector<int> out;
    if (s == "-")
        return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        out.push_back(atoi(tok.c_str()));
    return out;
}

static Expect loadExpect(const std::string &path) {
    std::ifstream f(path);
    CHECK(f.good());
    Expect e;
    std::string line;
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string kind;
        ss >> kind;
        if (kind == "clip") {
            ss >> e.name >> e.width >> e.height >> e.depth;
        } else if (kind == "P") {
            ExpPic p;
            int index;
            std::string before, after;
            ss >> index >> p.poc >> p.nal >> p.slices >> before >> after;
            p.before = parseList(before);
            p.after = parseList(after);
            CHECK(static_cast<size_t>(index) == e.pics.size());
            e.pics.push_back(p);
        } else if (kind == "S") {
            ExpSlice s;
            int index;
            ss >> index >> s.first >> s.type >> s.ppsid >> s.addr >> s.lsb >> s.stsps >> s.stidx >> s.rps >> s.strps;
            e.pics.at(index).list.push_back(s);
        }
    }
    return e;
}

struct KernelModel {
    uint32_t valid = 0;
    int32_t poc[16] {};
    bool started = false;

    bool accept(const NVHEVCPicture &p) const {
        if (!started && !nvHEVCIrap(p.nalType))
            return false;
        for (unsigned i = 0; i < 16; ++i)
            if (((p.refMask >> i) & 1U) && (!((valid >> i) & 1U) || poc[i] != p.refPoc[i]))
                return false;
        return true;
    }
    void commit(const NVHEVCPicture &p) {
        started = true;
        valid = p.refMask | (1U << p.slot);
        poc[p.slot] = p.poc;
    }
};

struct Decoded {
    NVHEVCPicture p;
    std::vector<uint8_t> stream;
    size_t length = 0;
};

static Decoded decodePicture(NVVAHEVC &dec,
                             KernelModel &kernel,
                             const apple::Blob &blob,
                             const std::vector<std::vector<uint8_t>> &nals,
                             bool padZeros,
                             unsigned startCode = 0) {
    std::vector<std::vector<uint8_t>> copies = nals;
    std::vector<NVVAHevcSlice> views;
    for (auto &c : copies) {
        const size_t real = c.size();
        if (startCode)
            c.insert(c.begin(), {0, 0, 0, 1});
        if (startCode == 3)
            c.erase(c.begin());
        if (padZeros)
            c.insert(c.end(), 5, 0);
        views.push_back({c.data(), static_cast<uint32_t>(c.size())});
        (void)real;
    }
    Decoded d;
    d.stream.resize(1 << 20);
    NVVAHEVC next = dec;
    const NVVAHevcInput in {blob.sps.data(), blob.pps.data(), views.data(), static_cast<uint32_t>(views.size())};
    CHECK(next.build(in, d.p, d.stream.data(), d.stream.size(), d.length));
    CHECK(kernel.accept(d.p));
    kernel.commit(d.p);
    dec = next;
    for (size_t j = 0; j < nals.size(); ++j) {
        const uint32_t o = d.p.offsets[j];
        CHECK(d.stream[o] == 0 && d.stream[o + 1] == 0 && d.stream[o + 2] == 1);
        CHECK(d.p.offsets[j + 1] - o == 3 + nals[j].size());
        CHECK(!memcmp(&d.stream[o + 3], nals[j].data(), nals[j].size()));
    }
    CHECK(d.p.offsets[nals.size()] == d.length);
    return d;
}

static void checkPack(const Decoded &d) {
    NVHEVCLayout layout {};
    CHECK(layout.derive(d.p, false));
    auto up = std::make_unique<NVVideoHevcUpload>();
    up->pack(d.p, layout);
    const auto &s = up->pic;
    CHECK(s.stream_len == d.p.offsets[d.p.sliceCount]);
    CHECK(s.pic_width_in_luma_samples == d.p.width && s.pic_height_in_luma_samples == d.p.height);
    CHECK(s.bit_depth_luma == d.p.bitDepth && s.bit_depth_chroma == d.p.bitDepth);
    CHECK(s.sw_start_code_e == 1 && s.tileformat == 1 && s.gob_height == 0 && s.chroma_format_idc == 1);
    CHECK(s.framestride[0] * layout.bps == layout.pitch && s.framestride[1] == s.framestride[0]);
    CHECK(s.curr_pic_idx == d.p.slot);
    CHECK(s.num_ref_frames == d.p.numRefFrames);
    CHECK(s.sw_hdr_skip_length == d.p.swHdrSkip);
    CHECK(s.num_bits_short_term_ref_pics_in_slice == d.p.stRpsBits);
    CHECK(s.num_delta_pocs_of_rps_idx == d.p.numDeltaPocsRps);
    CHECK(s.log2_max_pic_order_cnt_lsb_minus4 + 4U == d.p.log2MaxPocLsb);
    CHECK(s.IDR_picture_flag == nvHEVCIdr(d.p.nalType) && s.RAP_picture_flag == nvHEVCIrap(d.p.nalType));
    CHECK(s.init_qp == static_cast<unsigned>(26 + d.p.initQpMinus26 + 6 * (d.p.bitDepth - 8)));
    CHECK(s.log2_min_luma_coding_block_size == d.p.log2MinCb && s.log2_max_luma_coding_block_size == d.p.log2MaxCb);
    CHECK(s.num_tile_columns == d.p.numTileCols && s.num_tile_rows == d.p.numTileRows);
    CHECK(s.num_short_term_ref_pic_sets == d.p.numStRps);
    unsigned lt = 0;
    for (unsigned i = 0; i < 16; ++i) {
        if ((d.p.refMask >> i) & 1U) {
            const int dist = d.p.poc - d.p.refPoc[i];
            CHECK(s.RefDiffPicOrderCnts[i] == std::max(-128, std::min(127, dist)));
            if ((d.p.longTermMask >> i) & 1U)
                lt |= 1U << (15 - i);
        } else {
            CHECK(s.RefDiffPicOrderCnts[i] == 0);
        }
        CHECK(s.initreflistidxl0[i] == d.p.initL0[i] && s.initreflistidxl1[i] == d.p.initL1[i]);
    }
    CHECK(s.longtermflag == lt);
    CHECK(!memcmp(up->scaling, d.p.scaling, sizeof(up->scaling)));
    for (unsigned y = 0, k = 0; y < d.p.numTileRows; ++y)
        for (unsigned x = 0; x < d.p.numTileCols; ++x, ++k) {
            uint16_t w, h;
            memcpy(&w, up->tiles + 4 * k, 2);
            memcpy(&h, up->tiles + 4 * k + 2, 2);
            CHECK(w == d.p.colWidth[x] && h == d.p.rowHeight[y]);
        }
    const uint32_t words = up->encode(d.p, layout, 0x100000000ULL, 0x200000000ULL, false);
    CHECK(words > 20 && words <= 96);
    CHECK(up->commands[0] == ((1U << 29) | (1U << 16) | (4U << 13) | (NVC5B0_SET_APPLICATION_ID >> 2)));
    CHECK(up->commands[1] == NVC5B0_SET_APPLICATION_ID_ID_HEVC);
    CHECK(up->commands[words - 1] == (3U | (1U << 12)));
    const uint32_t withTop = up->encode(d.p, layout, 0x100000000ULL, 0x200000000ULL, true);
    CHECK(withTop == words + 2);
}

static void checkReparse(const Decoded &d, const ExpPic &e) {
    NVHEVCParseCtx ctx;
    CHECK(nvHEVCParseCtxFrom(d.p, ctx));
    CHECK(d.p.sliceCount == e.slices);
    for (size_t j = 0; j < e.list.size(); ++j) {
        NVHEVCSliceInfo s;
        const uint32_t o = d.p.offsets[j];
        CHECK(nvHEVCParseSliceHeader(ctx, d.stream.data() + o + 3, d.p.offsets[j + 1] - o - 3, s));
        const auto &x = e.list[j];
        CHECK(s.firstSlice == x.first && s.sliceType == x.type && s.ppsId == static_cast<unsigned>(x.ppsid));
        CHECK(s.address == static_cast<unsigned>(x.addr));
        CHECK(s.nalType == e.nal);
        if (!nvHEVCIdr(s.nalType)) {
            CHECK(s.pocLsb == static_cast<unsigned>(x.lsb) && s.stFromSps == x.stsps &&
                  s.stIdx == static_cast<unsigned>(x.stidx));
            CHECK(s.rpsBits == static_cast<unsigned>(x.rps) && s.stRpsBits == static_cast<unsigned>(x.strps));
        } else {
            CHECK(s.rpsBits == 0 && s.stRpsBits == 0);
        }
    }
}

static void checkRefs(const Decoded &d, const std::vector<int> &before, const std::vector<int> &after,
                      const std::vector<int> &lt) {
    const size_t nB = before.size(), nA = after.size(), nL = lt.size(), total = nB + nA + nL;
    CHECK(d.p.numRefFrames == total);
    for (unsigned i = 0; i < 16; ++i) {
        if (!total) {
            CHECK(d.p.initL0[i] == 0 && d.p.initL1[i] == 0);
            continue;
        }
        const size_t k = i % total;
        const int e0 = k < nB ? before[k] : k < nB + nA ? after[k - nB] : lt[k - nB - nA];
        const int e1 = k < nA ? after[k] : k < nA + nB ? before[k - nA] : lt[k - nB - nA];
        CHECK((d.p.refMask >> d.p.initL0[i]) & 1U);
        CHECK(d.p.refPoc[d.p.initL0[i]] == e0);
        CHECK(d.p.refPoc[d.p.initL1[i]] == e1);
    }
}

static void runClip(const std::string &name) {
    const Expect e = loadExpect(gData + "/" + name + ".expect");
    const auto nals = splitAnnexB(readFile(gData + "/" + name + ".hevc"));
    apple::Blob blob;
    apple::SpsInfo info {};
    std::vector<std::vector<std::vector<uint8_t>>> pictures;
    std::vector<apple::Blob> blobs;
    for (const auto &n : nals) {
        const unsigned t = n.type();
        if (t == 33)
            info = apple::parseSps(n, blob);
        else if (t == 34)
            apple::parsePps(n, blob);
        else if (nvHEVCVcl(t)) {
            if (n.bytes[2] & 0x80) {
                pictures.emplace_back();
                blobs.push_back(blob);
            }
            pictures.back().push_back(n.bytes);
        }
    }
    CHECK(info.width == e.width && info.height == e.height && info.depth == e.depth);
    CHECK(pictures.size() == e.pics.size());
    NVVAHEVC dec;
    KernelModel kernel;
    for (size_t i = 0; i < pictures.size(); ++i) {
        const auto &x = e.pics[i];
        const Decoded d = decodePicture(dec, kernel, blobs[i], pictures[i], i == 0 || i % 3 == 1, i % 3 == 2 ? 0 : 3 + i % 2);
        CHECK(d.p.poc == x.poc && d.p.nalType == x.nal);
        CHECK(d.p.width == e.width && d.p.height == e.height && d.p.bitDepth == e.depth);
        checkReparse(d, x);
        checkRefs(d, x.before, x.after, {});
        if (!nvHEVCIdr(d.p.nalType))
            CHECK(d.p.swHdrSkip == d.p.log2MaxPocLsb + d.p.rpsBits);
        else
            CHECK(d.p.swHdrSkip == 0 && !d.p.refMask);
        CHECK(((d.p.refMask >> d.p.slot) & 1U) == 0);
        CHECK(nvValidateHEVC(d.p, d.stream.data(), static_cast<uint32_t>(d.length)));
        if (i < 6 || i + 1 == pictures.size())
            checkPack(d);
    }
    printf("clip %s: %zu pictures ok\n", name.c_str(), pictures.size());
}

static void testScalingPack() {
    apple::Blob b;
    b.defaults(128, 64, 0);
    b.s<uint8_t>(0x1154, 1);
    b.p<uint8_t>(0xfc, 1);
    auto coef = [&](unsigned size, unsigned m, unsigned i) { return static_cast<uint32_t>((size * 37 + m * 11 + i) % 250 + 1); };
    for (unsigned size = 0; size < 4; ++size)
        for (unsigned m = 0; m < 6; ++m)
            for (unsigned i = 0; i < 64; ++i) {
                const uint32_t v = coef(size, m, i);
                memcpy(&b.pps[0x100 + 0xac + (size * 6 + m) * 256 + 4 * i], &v, 4);
            }
    for (unsigned i = 0; i < 6; ++i) {
        const uint32_t v = 10 + i;
        memcpy(&b.pps[0x100 + 0x18ac + 4 * i], &v, 4);
    }
    for (unsigned i = 0; i < 2; ++i) {
        const uint32_t v = 100 + i;
        memcpy(&b.pps[0x100 + 0x18ac + 24 + 4 * i], &v, 4);
    }
    uint8_t out[1024];
    memset(out, 0xee, sizeof(out));
    CHECK(NVVAHEVC::packScaling(b.sps.data(), b.pps.data(), out));
    for (unsigned i = 0; i < 6; ++i)
        CHECK(out[i] == 10 + i);
    CHECK(out[6] == 100 && out[7] == 101);
    for (unsigned i = 8; i < 16; ++i)
        CHECK(out[i] == 0);
    size_t base = 16;
    for (unsigned size = 0; size < 4; ++size) {
        const unsigned n = size ? 8 : 4;
        for (unsigned m = 0; m < (size == 3 ? 2U : 6U); ++m) {
            for (unsigned row = 0; row < n; ++row)
                for (unsigned col = 0; col < n; ++col)
                    CHECK(out[base + col * n + row] == coef(size, m, row * n + col));
            base += n * n;
        }
    }
    CHECK(base == kNVHEVCScalingUsed);
    for (size_t i = kNVHEVCScalingUsed; i < sizeof(out); ++i)
        CHECK(out[i] == 0);
    b.pps[0xfc] = 0;
    b.sps[0x1154] = 0;
    CHECK(NVVAHEVC::packScaling(b.sps.data(), b.pps.data(), out));
    for (unsigned i = 0; i < kNVHEVCScalingUsed; ++i)
        CHECK(out[i] == ((i >= 8 && i < 16) ? 0 : 16));
    b.pps[0xfc] = 1;
    const uint32_t zero = 0;
    memcpy(&b.pps[0x100 + 0xac + 5 * 4], &zero, 4);
    CHECK(!NVVAHEVC::packScaling(b.sps.data(), b.pps.data(), out));
    const uint32_t big = 300;
    memcpy(&b.pps[0x100 + 0xac + 5 * 4], &big, 4);
    CHECK(!NVVAHEVC::packScaling(b.sps.data(), b.pps.data(), out));
}

struct Synth {
    unsigned log2Lsb = 4, numSets = 0, numLtSps = 0, extraBits = 0, ctbs = 8;
    bool ltPresent = false, outputFlag = false, dependentEnabled = false;
};

struct SliceRec {
    uint64_t rpsBits = 0, stBits = 0;
};

struct RpsCode {
    enum Kind { None, Sps, Explicit, Inter } kind = None;
    unsigned idx = 0;
    std::vector<std::pair<unsigned, unsigned>> neg, pos;
    unsigned deltaIdxMinus1 = 0, sign = 0, absMinus1 = 0;
    std::vector<unsigned> used, useDelta;
    struct Lt {
        bool fromSps;
        unsigned idx, lsb, used, msb, cycle;
    };
    unsigned ltSpsCount = 0;
    std::vector<Lt> lts;
};

static std::vector<uint8_t> makeSlice(const Synth &cfg, unsigned nalType, bool first, bool dependent, unsigned addr,
                                      unsigned sliceType, unsigned lsb, const RpsCode &rps, SliceRec &rec) {
    TestBitWriter w;
    const bool idr = nvHEVCIdr(nalType), irap = nvHEVCIrap(nalType);
    w.put(first, 1);
    if (irap)
        w.put(0, 1);
    w.ue(0);
    if (!first) {
        if (cfg.dependentEnabled)
            w.put(dependent, 1);
        w.put(addr, nvHEVCCeilLog2(cfg.ctbs));
    }
    if (!dependent) {
        for (unsigned i = 0; i < cfg.extraBits; ++i)
            w.put(0, 1);
        w.ue(sliceType);
        if (cfg.outputFlag)
            w.put(1, 1);
        if (!idr) {
            w.put(lsb, cfg.log2Lsb);
            const uint64_t start = w.bits;
            if (rps.kind == RpsCode::Sps) {
                w.put(1, 1);
                if (cfg.numSets > 1)
                    w.put(rps.idx, nvHEVCCeilLog2(cfg.numSets));
            } else {
                w.put(0, 1);
                const uint64_t st = w.bits;
                if (cfg.numSets)
                    w.put(rps.kind == RpsCode::Inter, 1);
                if (rps.kind == RpsCode::Inter) {
                    w.ue(rps.deltaIdxMinus1);
                    w.put(rps.sign, 1);
                    w.ue(rps.absMinus1);
                    for (size_t j = 0; j < rps.used.size(); ++j) {
                        w.put(rps.used[j], 1);
                        if (!rps.used[j])
                            w.put(rps.useDelta[j], 1);
                    }
                } else {
                    w.ue(static_cast<uint32_t>(rps.neg.size()));
                    w.ue(static_cast<uint32_t>(rps.pos.size()));
                    for (auto &n : rps.neg) {
                        w.ue(n.first);
                        w.put(n.second, 1);
                    }
                    for (auto &n : rps.pos) {
                        w.ue(n.first);
                        w.put(n.second, 1);
                    }
                }
                rec.stBits = w.bits - st;
            }
            if (cfg.ltPresent) {
                if (cfg.numLtSps)
                    w.ue(rps.ltSpsCount);
                w.ue(static_cast<uint32_t>(rps.lts.size()) - rps.ltSpsCount);
                for (auto &l : rps.lts) {
                    if (l.fromSps) {
                        if (cfg.numLtSps > 1)
                            w.put(l.idx, nvHEVCCeilLog2(cfg.numLtSps));
                    } else {
                        w.put(l.lsb, cfg.log2Lsb);
                        w.put(l.used, 1);
                    }
                    w.put(l.msb, 1);
                    if (l.msb)
                        w.ue(l.cycle);
                }
            }
            rec.rpsBits = w.bits - start;
        }
    }
    w.put(1, 1);
    w.put(0x2a, 6);
    auto rbsp = w.finish();
    for (int i = 0; i < 9; ++i)
        rbsp.push_back(static_cast<uint8_t>(0x80 + i * 7));
    auto body = escape(rbsp);
    std::vector<uint8_t> nal {static_cast<uint8_t>(nalType << 1), 1};
    nal.insert(nal.end(), body.begin(), body.end());
    return nal;
}

struct SynthPic {
    unsigned nalType, sliceType, lsb;
    RpsCode rps;
    int poc;
    std::vector<int> before, after, lt;
    unsigned slicesPerPic = 1;
};

static RpsCode explicitRps(std::vector<std::pair<unsigned, unsigned>> neg, std::vector<std::pair<unsigned, unsigned>> pos) {
    RpsCode r;
    r.kind = RpsCode::Explicit;
    r.neg = neg;
    r.pos = pos;
    return r;
}

static void testSyntheticSequence(uint32_t depthRaw) {
    Synth cfg;
    cfg.numSets = 3;
    cfg.numLtSps = 2;
    cfg.ltPresent = true;
    cfg.outputFlag = true;
    cfg.extraBits = 1;
    cfg.dependentEnabled = true;
    apple::Blob b;
    b.defaults(256, 128, depthRaw);
    b.s<uint32_t>(0xe34, 0);
    b.s<uint32_t>(0x2a4c, 3);
    b.rps(0, {-1, -3}, {1, 1}, {}, {});
    b.rps(1, {-2}, {1}, {2, 6}, {1, 0});
    b.rps(2, {-1, -4}, {0, 1}, {}, {});
    b.s<uint8_t>(0x8dd8, 1);
    b.s<uint32_t>(0x8ddc, 2);
    b.s<uint32_t>(0x8de0, 0);
    b.s<uint32_t>(0x8de4, 8);
    b.s<uint8_t>(0x8e60, 1);
    b.s<uint8_t>(0x8e61, 0);
    b.p<uint8_t>(0x08, 1);
    b.p<uint8_t>(0x09, 1);
    b.p<uint32_t>(0x0c, 1);

    std::vector<SynthPic> seq;
    {
        SynthPic p {};
        p.nalType = 19;
        p.sliceType = 2;
        p.poc = 0;
        p.slicesPerPic = 3;
        seq.push_back(p);
    }
    {
        SynthPic p {};
        p.nalType = 1;
        p.sliceType = 1;
        p.lsb = 8;
        p.poc = 8;
        p.rps = explicitRps({{7, 1}}, {});
        p.before = {0};
        seq.push_back(p);
    }
    {
        SynthPic p {};
        p.nalType = 1;
        p.sliceType = 0;
        p.lsb = 4;
        p.poc = 4;
        p.rps = explicitRps({{3, 1}}, {{3, 1}});
        p.before = {0};
        p.after = {8};
        p.slicesPerPic = 2;
        seq.push_back(p);
    }
    {
        SynthPic p {};
        p.nalType = 0;
        p.sliceType = 0;
        p.lsb = 2;
        p.poc = 2;
        p.rps.kind = RpsCode::Sps;
        p.rps.idx = 1;
        p.before = {0};
        p.after = {4};
        seq.push_back(p);
    }
    {
        SynthPic p {};
        p.nalType = 1;
        p.sliceType = 0;
        p.lsb = 6;
        p.poc = 6;
        p.rps.kind = RpsCode::Inter;
        p.rps.deltaIdxMinus1 = 1;
        p.rps.sign = 1;
        p.rps.absMinus1 = 3;
        p.rps.used = {1, 1, 1, 0};
        p.rps.useDelta = {1, 1, 1, 1};
        p.before = {4, 0};
        p.after = {8};
        seq.push_back(p);
    }
    {
        SynthPic p {};
        p.nalType = 1;
        p.sliceType = 1;
        p.lsb = 12;
        p.poc = 12;
        p.rps = explicitRps({{3, 1}}, {});
        p.rps.ltSpsCount = 1;
        p.rps.lts.push_back({true, 0, 0, 1, 0, 0});
        p.rps.lts.push_back({false, 0, 4, 0, 0, 0});
        p.before = {8};
        p.lt = {0};
        seq.push_back(p);
    }
    {
        SynthPic p {};
        p.nalType = 1;
        p.sliceType = 1;
        p.lsb = 0;
        p.poc = 16;
        p.rps = explicitRps({{3, 1}}, {});
        p.rps.lts.push_back({false, 0, 0, 1, 1, 1});
        p.before = {12};
        p.lt = {0};
        seq.push_back(p);
    }
    {
        SynthPic p {};
        p.nalType = 1;
        p.sliceType = 1;
        p.lsb = 4;
        p.poc = 20;
        p.rps = explicitRps({{4, 1}}, {});
        p.before = {16};
        seq.push_back(p);
    }
    {
        SynthPic p {};
        p.nalType = 20;
        p.sliceType = 2;
        p.poc = 0;
        seq.push_back(p);
    }
    {
        SynthPic p {};
        p.nalType = 1;
        p.sliceType = 1;
        p.lsb = 3;
        p.poc = 3;
        p.rps = explicitRps({{2, 1}}, {});
        p.before = {0};
        seq.push_back(p);
    }

    NVVAHEVC dec;
    KernelModel kernel;
    for (size_t i = 0; i < seq.size(); ++i) {
        const auto &sp = seq[i];
        std::vector<std::vector<uint8_t>> nals;
        SliceRec first;
        for (unsigned k = 0; k < sp.slicesPerPic; ++k) {
            SliceRec rec;
            const bool dependent = k == 2;
            nals.push_back(makeSlice(cfg, sp.nalType, k == 0, dependent, k * 3, sp.sliceType, sp.lsb, sp.rps, rec));
            if (!k)
                first = rec;
        }
        const Decoded d = decodePicture(dec, kernel, b, nals, i % 2 == 0);
        CHECK(d.p.poc == sp.poc && d.p.nalType == sp.nalType && d.p.sliceCount == sp.slicesPerPic);
        CHECK(d.p.bitDepth == 8 + depthRaw);
        checkRefs(d, sp.before, sp.after, sp.lt);
        const bool idr = nvHEVCIdr(sp.nalType);
        CHECK(d.p.outputFlagPresent == 1 && d.p.numExtraBits == 1 && d.p.dependentSlices == 1);
        CHECK(d.p.swHdrSkip == 1U + (idr ? 0U : d.p.log2MaxPocLsb + first.rpsBits));
        CHECK(d.p.rpsBits == first.rpsBits);
        CHECK(d.p.stRpsBits == first.stBits);
        CHECK(d.p.numLtSps == 2 && d.p.ltSpsUsedMask == 1 && d.p.numStRps == 3);
        if (sp.rps.kind == RpsCode::Inter)
            CHECK(d.p.numDeltaPocsRps == 3);
        else
            CHECK(d.p.numDeltaPocsRps == 0);
        unsigned lt = 0;
        for (unsigned s = 0; s < 16; ++s)
            if ((d.p.longTermMask >> s) & 1U)
                ++lt;
        CHECK(lt == (i == 5 ? 2U : i == 6 ? 1U : 0U));
        if (i == 3) {
            unsigned kept = 0;
            for (unsigned s = 0; s < 16; ++s)
                if ((d.p.refMask >> s) & 1U) {
                    ++kept;
                    CHECK(d.p.refPoc[s] == 0 || d.p.refPoc[s] == 4 || d.p.refPoc[s] == 8);
                }
            CHECK(kept == 3);
        }
        if (i == 4)
            CHECK(nvHEVCPopcount(d.p.refMask) == 4);
        if (i == 7) {
            CHECK(d.p.numRefFrames == 1 && d.p.refMask != 0);
            CHECK(d.p.refPoc[d.p.initL0[0]] == 16);
        }
        if (i == 8)
            CHECK(d.p.refMask == 0 && d.p.slot == 0 && d.p.numRefFrames == 0);
        checkPack(d);
    }
    printf("synthetic sequence (%u-bit): %zu pictures ok\n", 8 + depthRaw, seq.size());
}

static void testParserLongTermEscape() {
    Synth cfg;
    cfg.ltPresent = true;
    cfg.numLtSps = 1;
    cfg.log2Lsb = 8;
    SliceRec rec;
    RpsCode r = explicitRps({{0, 1}}, {});
    r.ltSpsCount = 0;
    r.lts.push_back({false, 0, 0x55, 1, 1, 0x3ffffff});
    r.lts.push_back({false, 0, 0x01, 0, 1, 0x2000000});
    const auto nal = makeSlice(cfg, 1, true, false, 0, 1, 7, r, rec);
    bool escaped = false;
    for (size_t i = 2; i + 2 < nal.size() && !escaped; ++i)
        escaped = nal[i] == 0 && nal[i + 1] == 0 && nal[i + 2] == 3;
    CHECK(escaped);
    NVHEVCSetInfo sets[1] {};
    NVHEVCParseCtx ctx {};
    ctx.log2MaxPocLsb = 8;
    ctx.numLtSps = 1;
    ctx.longTermPresent = 1;
    ctx.ltSpsUsedMask = 1;
    ctx.picSizeInCtbs = 8;
    ctx.sets = sets;
    NVHEVCSliceInfo s;
    CHECK(nvHEVCParseSliceHeader(ctx, nal.data(), nal.size(), s));
    CHECK(s.rpsBits == rec.rpsBits && s.stRpsBits == rec.stBits && s.numLtPics == 2 && s.numLtSps == 0);
    CHECK(s.lt[0].msbDelta == 0x3ffffff && s.lt[1].msbDelta == 0x2000000 && s.lt[0].used == 1 && s.lt[1].used == 0);
    CHECK(s.pocLsb == 7 && s.numPicTotalCurr == 2);
    CHECK(!nvHEVCParseSliceHeader(ctx, nal.data(), 5, s));
    auto bad = nal;
    bad[0] |= 0x80;
    CHECK(!nvHEVCParseSliceHeader(ctx, bad.data(), bad.size(), s));
    bad = nal;
    bad[1] = 0;
    CHECK(!nvHEVCParseSliceHeader(ctx, bad.data(), bad.size(), s));
    bad = nal;
    bad[1] = 1 | (1 << 3);
    CHECK(!nvHEVCParseSliceHeader(ctx, bad.data(), bad.size(), s));
}

static void testTiles() {
    apple::Blob b;
    b.defaults(256, 128, 2);
    b.p<uint8_t>(0x34, 1);
    b.p<uint32_t>(0x38, 2);
    b.p<uint32_t>(0x3c, 1);
    b.p<uint8_t>(0x40, 0);
    b.p<uint32_t>(0x44, 0);
    b.p<uint32_t>(0x48, 1);
    b.p<uint32_t>(0x94, 0);
    b.p<uint8_t>(0xec, 1);
    Synth cfg;
    SliceRec rec;
    std::vector<std::vector<uint8_t>> nals {makeSlice(cfg, 19, true, false, 0, 2, 0, RpsCode(), rec)};
    NVVAHEVC dec;
    KernelModel kernel;
    Decoded d = decodePicture(dec, kernel, b, nals, false);
    CHECK(d.p.tilesEnabled && d.p.numTileCols == 3 && d.p.numTileRows == 2 && d.p.loopFilterAcrossTiles == 1);
    CHECK(d.p.colWidth[0] == 1 && d.p.colWidth[1] == 2 && d.p.colWidth[2] == 1 && d.p.colWidth[3] == 0);
    CHECK(d.p.rowHeight[0] == 1 && d.p.rowHeight[1] == 1 && d.p.rowHeight[2] == 0);
    CHECK(d.p.bitDepth == 10);
    checkPack(d);

    b.p<uint8_t>(0x40, 1);
    for (unsigned i = 0; i < 20; ++i)
        b.p<uint32_t>(0x44 + 4 * i, 77);
    NVVAHEVC dec2;
    KernelModel kernel2;
    d = decodePicture(dec2, kernel2, b, nals, false);
    CHECK(d.p.colWidth[0] == 1 && d.p.colWidth[1] == 1 && d.p.colWidth[2] == 2);
    CHECK(d.p.rowHeight[0] == 1 && d.p.rowHeight[1] == 1);

    apple::Blob bad = b;
    bad.p<uint8_t>(0x40, 0);
    bad.p<uint32_t>(0x44, 5);
    NVVAHEVC dec3;
    std::vector<uint8_t> out(1 << 16);
    size_t len;
    NVHEVCPicture p;
    std::vector<NVVAHevcSlice> views {{nals[0].data(), static_cast<uint32_t>(nals[0].size())}};
    CHECK(!dec3.build({bad.sps.data(), bad.pps.data(), views.data(), 1}, p, out.data(), out.size(), len));
    bad = b;
    bad.p<uint32_t>(0x38, 20);
    CHECK(!dec3.build({bad.sps.data(), bad.pps.data(), views.data(), 1}, p, out.data(), out.size(), len));
    bad = b;
    bad.p<uint8_t>(0x34, 0);
    d = decodePicture(dec3, kernel2 = KernelModel(), bad, nals, false);
    CHECK(!d.p.tilesEnabled && d.p.numTileCols == 1 && d.p.numTileRows == 1 && d.p.colWidth[0] == 4 &&
          d.p.rowHeight[0] == 2);
}

static void testBuildRejects() {
    apple::Blob b;
    b.defaults(256, 128, 0);
    Synth cfg;
    SliceRec rec;
    const auto idr = makeSlice(cfg, 19, true, false, 0, 2, 0, RpsCode(), rec);
    std::vector<NVVAHevcSlice> views {{idr.data(), static_cast<uint32_t>(idr.size())}};
    std::vector<uint8_t> out(1 << 16);
    size_t len = 0;
    NVHEVCPicture p;
    NVVAHEVC dec;
    auto build = [&](const apple::Blob &blob, const std::vector<NVVAHevcSlice> &v) {
        NVVAHEVC fresh;
        return fresh.build({blob.sps.data(), blob.pps.data(), v.data(), static_cast<uint32_t>(v.size())}, p, out.data(),
                           out.size(), len);
    };
    CHECK(build(b, views));
    CHECK(!build(b, {}));
    {
        apple::Blob x = b;
        x.s<uint32_t>(0xe08, 3);
        CHECK(!build(x, views));
        x = b;
        x.s<uint32_t>(0xe2c, 4);
        x.s<uint32_t>(0xe30, 4);
        CHECK(!build(x, views));
        x = b;
        x.s<uint32_t>(0xe30, 2);
        CHECK(!build(x, views));
        x = b;
        x.s<uint8_t>(0xe0c, 1);
        CHECK(!build(x, views));
        x = b;
        x.s<uint32_t>(0xe10, 9000);
        CHECK(!build(x, views));
        x = b;
        x.s<uint32_t>(0xe14, 8);
        CHECK(!build(x, views));
        x = b;
        x.s<uint32_t>(0x2a4c, 65);
        CHECK(!build(x, views));
        x = b;
        x.s<uint32_t>(0x8ddc, 33);
        CHECK(!build(x, views));
        x = b;
        x.s<uint32_t>(0xe3c, 16);
        CHECK(!build(x, views));
        x = b;
        x.p<uint32_t>(0x14, 15);
        CHECK(!build(x, views));
        x = b;
        x.p<uint32_t>(0x0c, 8);
        CHECK(!build(x, views));
        x = b;
        x.p<int32_t>(0x28, 13);
        CHECK(!build(x, views));
        x = b;
        x.p<uint8_t>(0x19f1, 1);
        CHECK(!build(x, views));
    }
    const auto tcra = makeSlice(cfg, 1, true, false, 0, 1, 1, explicitRps({{0, 1}}, {}), rec);
    std::vector<NVVAHevcSlice> nonIrap {{tcra.data(), static_cast<uint32_t>(tcra.size())}};
    CHECK(!build(b, nonIrap));
    std::vector<NVVAHevcSlice> shortSlice {{idr.data(), 2}};
    CHECK(!build(b, shortSlice));
    std::vector<NVVAHevcSlice> nullSlice {{nullptr, 10}};
    CHECK(!build(b, nullSlice));
    std::vector<uint8_t> tiny(32);
    size_t outLen;
    CHECK(!dec.build({b.sps.data(), b.pps.data(), views.data(), 1}, p, tiny.data(), 4, outLen));
    CHECK(!dec.active());
    std::vector<NVVAHevcSlice> many(kNVHEVCMaxSlices + 1, views[0]);
    CHECK(!build(b, many));
    CHECK(dec.build({b.sps.data(), b.pps.data(), views.data(), 1}, p, out.data(), out.size(), outLen));
    CHECK(dec.active() && dec.sessionWidth() == 256 && dec.sessionHeight() == 128 && dec.sessionDepth() == 8);
    apple::Blob resized = b;
    resized.s<uint32_t>(0xe10, 128);
    NVVAHEVC copy = dec;
    CHECK(!copy.build({resized.sps.data(), resized.pps.data(), views.data(), 1}, p, out.data(), out.size(), outLen));
    CHECK(copy.keptMask() == dec.keptMask());
}

static Decoded baseline(std::vector<uint8_t> &storage) {
    Expect e = loadExpect(gData + "/main_bframes_slices.expect");
    const auto nals = splitAnnexB(readFile(gData + "/main_bframes_slices.hevc"));
    apple::Blob blob;
    std::vector<std::vector<std::vector<uint8_t>>> pictures;
    std::vector<apple::Blob> blobs;
    for (const auto &n : nals) {
        const unsigned t = n.type();
        if (t == 33)
            apple::parseSps(n, blob);
        else if (t == 34)
            apple::parsePps(n, blob);
        else if (nvHEVCVcl(t)) {
            if (n.bytes[2] & 0x80) {
                pictures.emplace_back();
                blobs.push_back(blob);
            }
            pictures.back().push_back(n.bytes);
        }
    }
    NVVAHEVC dec;
    KernelModel kernel;
    Decoded d;
    for (size_t i = 0; i < 6; ++i)
        d = decodePicture(dec, kernel, blobs[i], pictures[i], false);
    CHECK(d.p.numRefFrames >= 2);
    storage = d.stream;
    return d;
}

static void testKernelValidation() {
    std::vector<uint8_t> storage;
    const Decoded base = baseline(storage);
    const uint32_t bytes = static_cast<uint32_t>(base.length);
    CHECK(nvValidateHEVC(base.p, base.stream.data(), bytes));
    auto bad = [&](auto mutate) {
        NVHEVCPicture p = base.p;
        std::vector<uint8_t> s = base.stream;
        uint32_t n = bytes;
        mutate(p, s, n);
        return nvValidateHEVC(p, s.data(), n);
    };
    typedef NVHEVCPicture P;
    typedef std::vector<uint8_t> S;
    CHECK(!bad([](P &p, S &, uint32_t &) { p.sliceCount = 0; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.sliceCount = kNVHEVCMaxSlices + 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.sliceCount = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.offsets[0] = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.offsets[p.sliceCount + 1] = 4; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.offsets[1] = p.offsets[0]; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.offsets[1] += 1; }));
    CHECK(!bad([](P &, S &, uint32_t &n) { n += 1; }));
    CHECK(!bad([](P &, S &, uint32_t &n) { n = kNVVideoMaxStream + 1; }));
    CHECK(!bad([](P &, S &, uint32_t &n) { n = 0; }));
    CHECK(!bad([](P &p, S &s, uint32_t &) { s[p.offsets[0] + 2] = 0; }));
    CHECK(!bad([](P &p, S &s, uint32_t &) { s[p.offsets[1]] = 1; }));
    CHECK(!bad([](P &p, S &s, uint32_t &) { s[p.offsets[0] + 3] |= 0x80; }));
    CHECK(!bad([](P &p, S &s, uint32_t &) { s[p.offsets[1] + 5] ^= 0x80; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.slot = p.slotCount; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.slotCount = 17; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.slotCount = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.refMask |= 1U << p.slot; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.refMask |= 1U << 15; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.longTermMask = 0x8000; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.refPoc[15] = 4; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.initL0[0] = 15; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.initL1[3] = p.slot; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numRefFrames = 17; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numRefFrames += 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numRefFrames = 0; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.rpsBits += 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.rpsBits = 5000; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.stRpsBits += 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.stRpsBits = p.rpsBits + 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.swHdrSkip += 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numDeltaPocsRps = 17; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numDeltaPocsRps = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.poc += 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.nalType = 19; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.nalType = 40; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.width = 0; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.width = 8200; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.height = 65535; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.width = 130; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.bitDepth = 12; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.bitDepth = 9; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.log2MaxCb = 7; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.log2MinCb = 2; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.log2MaxTb = 6; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.maxThInter = 9; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.amp = 2; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.pad0 = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.picQpPad1 = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.reserved[2] = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.pcm = 0; p.pcmBitsLuma = 3; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.pcm = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.log2MaxPocLsb = 3; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.log2MaxPocLsb = 17; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numStRps = 65; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numLtSps = 33; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numLtSps = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numRefIdxL0 = 0; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numRefIdxL1 = 16; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numExtraBits = 8; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.initQpMinus26 = -27; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.cbQpOffset = 13; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.tcOffsetDiv2 = 7; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.diffCuQpDeltaDepth = 5; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.log2ParallelMerge = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.log2ParallelMerge = 7; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.sets[3].numDelta = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numTileCols = 0; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numTileCols = 21; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numTileRows = 23; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.numTileCols = 2; p.tilesEnabled = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.colWidth[0] += 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.rowHeight[5] = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.loopFilterAcrossTiles = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.scaling[0] = 0; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.scaling[9] = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.scaling[1023] = 1; }));
    CHECK(!bad([](P &p, S &, uint32_t &) { p.scaling[kNVHEVCScalingUsed - 1] = 0; }));
    printf("kernel validation: malformed requests rejected\n");
}

static void testLayoutBounds() {
    NVHEVCPicture p {};
    p.width = 8192;
    p.height = 8192;
    p.bitDepth = 10;
    p.slotCount = 16;
    NVHEVCLayout l {};
    CHECK(l.derive(p, true) && l.bytes <= kNVHEVCMaxSessionBytes);
    p.width = 1920;
    p.height = 1088;
    p.bitDepth = 8;
    p.slotCount = 6;
    CHECK(l.derive(p, false));
    CHECK(l.pitch == 1920 && l.alignedH == 1088 && l.bps == 1);
    CHECK(l.colocOffset == l.dpbBytes && l.filterOffset > l.colocOffset && l.intraOffset >= l.filterOffset + l.filterBytes);
    CHECK(l.bytes % 65536 == 0 && l.sliceInfoOffset + 65536 <= l.bytes);
    CHECK(l.fltBsd > l.fltSao && l.fltAbove > l.fltBsd && l.fltSaoAbove > l.fltAbove && l.fltEdge > l.fltSaoAbove);
    CHECK(l.derive(p, true) && l.intraBytes == 16384);
    p.width = 40;
    CHECK(!l.derive(p, false));
    p.width = 1920;
    p.bitDepth = 12;
    CHECK(!l.derive(p, false));
    p.bitDepth = 10;
    p.slotCount = 1;
    CHECK(!l.derive(p, false));
}

static void testRegistryTable() {
    CHECK(nvVideoImplementedDecodeMask(NVRM_ARCH_TURING, 0xc4b0) == (kNVVideoCodecH264 | kNVVideoCodecHEVC | kNVVideoCodecVP9));
    CHECK(nvVideoImplementedDecodeMask(NVRM_ARCH_AMPERE, 0xc6b0) == (kNVVideoCodecH264 | kNVVideoCodecHEVC | kNVVideoCodecVP9));
    CHECK(nvVideoImplementedDecodeMask(NVRM_ARCH_BLACKWELL, 0xcdb0) == (kNVVideoCodecH264 | kNVVideoCodecHEVC | kNVVideoCodecVP9));
    CHECK(nvVideoImplementedDecodeMask(NVRM_ARCH_TURING, 0) == 0);
    CHECK(nvVideoImplementedDecodeMask(NVRM_ARCH_UNSUPPORTED, 0xc4b0) == 0);
    CHECK(!nvVideoNeedsIntraTop(0xc6b0) && nvVideoNeedsIntraTop(0xc7b0) && nvVideoNeedsIntraTop(0xcdb0));
    CHECK(nvVideoSingleCodec(kNVVideoCodecHEVC) && !nvVideoSingleCodec(kNVVideoCodecHEVC | kNVVideoCodecH264) &&
          !nvVideoSingleCodec(0));
    const auto &h = kNVVideoRegistryCodecs[0];
    CHECK(h.codec == kNVVideoCodecHEVC && !strcmp(h.flagKey, "IOGVAHEVCDecode") && !strcmp(h.flagValue, "1"));
    CHECK(!strcmp(h.capsKey, "IOGVAHEVCDecodeCapabilities") && h.profileCount == 2 && h.profiles[0] == 1 &&
          h.profiles[1] == 2 && h.maxLevel == 153);
    for (const auto &c : kNVVideoRegistryCodecs)
        if (c.codec == kNVVideoCodecVP9)
            CHECK((kNVVideoImplementedDecode & c.codec) && !strcmp(c.flagKey, "IOGVAXDecode") && c.profileCount == 2 &&
                  c.profiles[0] == 0 && c.profiles[1] == 2);
    CHECK(kNVVideoMaxStream == (24U << 20) && sizeof(NVVideoDecode) == 32);
}

int main(int argc, char **argv) {
    gData = argc > 1 ? argv[1] : "tests/data";
    testRegistryTable();
    testLayoutBounds();
    testScalingPack();
    testParserLongTermEscape();
    testSyntheticSequence(0);
    testSyntheticSequence(2);
    testTiles();
    testBuildRejects();
    runClip("main_bframes_slices");
    runClip("main_opengop_wpp_scaling");
    runClip("main_pyramid_ref4");
    runClip("main10_bframes_slices");
    runClip("main10_pyramid_wpp");
    testKernelValidation();
    printf("hevc host tests passed\n");
    return 0;
}
