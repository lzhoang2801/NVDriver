#ifndef nvdriver_hevc_test_support_hpp
#define nvdriver_hevc_test_support_hpp

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include <NVGeForce/NVVideoHEVC.hpp>

#define CHECK(x)                                                         \
    do {                                                                 \
        if (!(x)) {                                                      \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
            exit(1);                                                     \
        }                                                                \
    } while (0)

static const uint8_t kDefaultIntra8[64] = {
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21, 24, 22, 22, 24,
    24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31, 29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115};
static const uint8_t kDefaultInter8[64] = {
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24,
    24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28, 28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91};

struct TestNal {
    std::vector<uint8_t> bytes;
    unsigned type() const { return (bytes[0] >> 1) & 63U; }
};

static inline std::vector<uint8_t> readFile(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

static inline std::vector<TestNal> splitAnnexB(const std::vector<uint8_t> &data) {
    std::vector<size_t> starts;
    for (size_t i = 0; i + 3 <= data.size(); ++i)
        if (!data[i] && !data[i + 1] && data[i + 2] == 1)
            starts.push_back(i + 3);
    std::vector<TestNal> out;
    for (size_t k = 0; k < starts.size(); ++k) {
        size_t end = k + 1 < starts.size() ? starts[k + 1] - 3 : data.size();
        while (end > starts[k] && !data[end - 1])
            --end;
        out.push_back({std::vector<uint8_t>(data.begin() + starts[k], data.begin() + end)});
    }
    return out;
}

class TestBitWriter {
    std::vector<uint8_t> out;
    unsigned used = 0;

public:
    uint64_t bits = 0;
    void put(uint32_t value, unsigned n) {
        for (unsigned i = 0; i < n; ++i) {
            if (!used)
                out.push_back(0);
            out.back() |= static_cast<uint8_t>(((value >> (n - 1 - i)) & 1U) << (7 - used));
            used = (used + 1) & 7U;
            ++bits;
        }
    }
    void ue(uint32_t v) {
        const uint64_t x = static_cast<uint64_t>(v) + 1;
        unsigned n = 0;
        while ((x >> (n + 1)) != 0)
            ++n;
        put(0, n);
        put(static_cast<uint32_t>(x), n + 1);
    }
    void se(int32_t v) { ue(v > 0 ? static_cast<uint32_t>(2 * v - 1) : static_cast<uint32_t>(-2 * v)); }
    std::vector<uint8_t> finish() {
        put(1, 1);
        while (used)
            put(0, 1);
        return out;
    }
};

static inline std::vector<uint8_t> escape(const std::vector<uint8_t> &rbsp) {
    std::vector<uint8_t> out;
    unsigned zeros = 0;
    for (uint8_t b : rbsp) {
        if (zeros >= 2 && b <= 3) {
            out.push_back(3);
            zeros = 0;
        }
        out.push_back(b);
        zeros = b ? 0 : zeros + 1;
    }
    return out;
}

namespace apple {

constexpr size_t kSpsSize = 0x1a1dc, kPpsSize = 0x28b0;

struct Blob {
    std::vector<uint8_t> sps = std::vector<uint8_t>(kSpsSize), pps = std::vector<uint8_t>(kPpsSize);
    template <typename T> void s(size_t o, T v) { memcpy(&sps[o], &v, sizeof(v)); }
    template <typename T> void p(size_t o, T v) { memcpy(&pps[o], &v, sizeof(v)); }

    void rps(unsigned idx, const std::vector<int> &d0, const std::vector<int> &u0, const std::vector<int> &d1,
             const std::vector<int> &u1) {
        const size_t base = 0x2a50 + idx * 0x188;
        s<uint32_t>(base + 0xdc, static_cast<uint32_t>(d0.size()));
        s<uint32_t>(base + 0xe0, static_cast<uint32_t>(d1.size()));
        s<uint32_t>(base + 0xe4, static_cast<uint32_t>(d0.size() + d1.size()));
        for (size_t i = 0; i < d0.size(); ++i) {
            s<int32_t>(base + 0x108 + 4 * i, d0[i]);
            s<uint8_t>(base + 0xe8 + i, static_cast<uint8_t>(u0[i]));
        }
        for (size_t i = 0; i < d1.size(); ++i) {
            s<int32_t>(base + 0x148 + 4 * i, d1[i]);
            s<uint8_t>(base + 0xf8 + i, static_cast<uint8_t>(u1[i]));
        }
    }

    void defaults(uint32_t width, uint32_t height, uint32_t depthRaw) {
        s<uint32_t>(0xe08, 1);
        s<uint32_t>(0xe10, width);
        s<uint32_t>(0xe14, height);
        s<uint32_t>(0xe2c, depthRaw);
        s<uint32_t>(0xe30, depthRaw);
        s<uint32_t>(0xe34, 4);
        s<uint32_t>(0xe3c, 4);
        s<uint32_t>(0x113c, 0);
        s<uint32_t>(0x1140, 3);
        s<uint32_t>(0x1144, 0);
        s<uint32_t>(0x1148, 3);
        s<uint32_t>(0x114c, 2);
        s<uint32_t>(0x1150, 2);
        s<uint8_t>(0x2a34, 1);
        s<uint8_t>(0x2a35, 1);
        s<uint8_t>(0x8e80, 1);
        s<uint8_t>(0x8e81, 1);
        p<uint8_t>(0x10, 1);
        p<uint8_t>(0xed, 1);
        p<uint32_t>(0x19e0, 0);
    }
};

}

#endif
