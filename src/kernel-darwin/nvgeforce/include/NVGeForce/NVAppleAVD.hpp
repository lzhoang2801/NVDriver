//
// NVAppleAVD.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvappleavd_hpp
#define nvgeforce_nvappleavd_hpp

#include <stdint.h>
#include <string.h>

class IOService;
class NVAccelerator;

namespace NVAVD {
IOService *publish(NVAccelerator *owner);

static constexpr unsigned kFrameCount = 16, kRingBytes = kFrameCount * 0xe58;
static constexpr unsigned kShowExisting = 0x33;

static inline bool supported(int major, const char *build) { return major == 25 && !strcmp(build, "25G342"); }

static inline bool accepts(uint32_t selector, uint64_t in, uint64_t out, bool async) {
    struct Size {
        unsigned input, output;
    };
    static constexpr Size sizes[] {
        {0x1d0, 0xc8}, {4, 0xdc8}, {0xb50, 4}, {0x30, 0xb0}, {0xb8, 4}, {}, {}, {}, {0x10, 4}};
    return selector < sizeof(sizes) / sizeof(sizes[0]) &&
           sizes[selector].input &&
           sizes[selector].input == in &&
           sizes[selector].output == out &&
           async == (selector == 8);
}

enum class DecodeStage : unsigned {
    Status = 1,
    SampleKey = 2,
    SampleRange = 3,
    OutputID = 4,
    OutputMapping = 5,
    GpuAdmission = 6,
    MissingSession = 7,
    SessionAllocation = 8,
    Stamps = 9,
    VaSpace = 10,
    NvdecChannel = 11,
    CopyChannel = 12,
    Upload = 13,
    Snapshot = 14,
    Obu = 15,
    FrameHeader = 16,
    Tiles = 17,
    FramePlan = 18,
    ShowMismatch = 19,
    MissingReference = 20,
    LayoutTransition = 21,
    LayoutDerivation = 22,
    SurfaceDescription = 23,
    Staging = 24,
    VramAllocation = 25,
    CopyClear = 26,
    CommandCapacity = 27,
    NvdecSubmit = 28,
    Retirement = 29,
    OutputDelivery = 30,
};

enum class MapReason : unsigned {
    Arguments = 1,
    Duplicate = 2,
    NoSlot = 3,
    SurfaceLookup = 4,
    Extent = 5,
    Budget = 6,
    SharedBudget = 7,
    SharedAllocation = 8,
    Descriptor = 9,
};

struct MappingKey {
    uint64_t address;
    uint32_t surface, index;

    bool matches(const MappingKey &other) const {
        return address == other.address && surface == other.surface && index == other.index;
    }
};

struct Message {
    uint8_t input[0xb50], output[0xdc8];

    template <typename T> T read(unsigned offset) const {
        T v;
        memcpy(&v, input + offset, sizeof(v));
        return v;
    }
    template <typename T> void write(unsigned offset, T value) { memcpy(output + offset, &value, sizeof(value)); }
    MappingKey key(unsigned base) const {
        return {read<uint64_t>(base), read<uint32_t>(base + 0x98), read<uint32_t>(base + 0x9c)};
    }

    void created(uint64_t ring, uint64_t info, uint64_t state) {
        write(0, 1U);
        write(0x10, ring);
        write(0x18, info);
        write(0x28, state);
        // The VP instruction FIFO uses the large entry above 2024 groups of 4096 pixels.
        const uint64_t groups = (static_cast<uint64_t>(read<uint32_t>(0)) * read<uint32_t>(4)) >> 12;
        write<uint64_t>(0x38, groups > 2024 ? 8U << 20 : 1U << 20);
        write(0x40, 400U);
    }
};

// Teardown keeps Busy set so only the last call or the first idle stop/free can disconnect.
class Admission {
    enum : unsigned { Busy = 1, Closed = 2 };
    unsigned state = 0;

public:
    bool begin() {
        unsigned idle = 0;
        return __atomic_compare_exchange_n(&state, &idle, Busy, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
    }
    bool end() {
        unsigned busy = Busy;
        return !__atomic_compare_exchange_n(&state, &busy, 0, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    }
    void markClosed() { __atomic_fetch_or(&state, Closed, __ATOMIC_RELEASE); }
    bool claimTeardown() { return !(__atomic_fetch_or(&state, Busy | Closed, __ATOMIC_ACQ_REL) & Busy); }
    bool closed() const { return (__atomic_load_n(&state, __ATOMIC_ACQUIRE) & Closed) != 0; }
};

static inline bool matchesFormat(uint32_t format, unsigned depth, bool &packed) {
    packed = format == 'p420' || format == 'pf20';
    return depth == 8 ? format == '420v' || format == '420f'
                      : depth == 10 && (format == 'x420' || format == 'xf20' || packed);
}

static inline void packRow(const uint16_t *src, uint8_t *dst, unsigned samples, bool chroma) {
    const unsigned group = chroma ? 6U : 3U;
    for (unsigned i = 0; i < samples; i += group) {
        uint32_t words[2] {};
        for (unsigned j = 0; j < group && i + j < samples; ++j)
            words[j / 3] |= static_cast<uint32_t>(src[i + j] >> 6) << (10 * (j % 3));
        memcpy(dst, words, chroma ? 8U : 4U);
        dst += chroma ? 8U : 4U;
    }
}
}

#endif
