//
// NVHDASink.hpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvhda_sink_hpp
#define nvhda_sink_hpp

#include <stdint.h>

struct NVHDAPCM {
    // CTA rates start at HDA PCM bit 4. SDnFMT encodes the 44.1/48 kHz base, multiplier and divisor.
    static constexpr uint32_t kRates[] {32000, 44100, 48000, 88200, 96000, 176400, 192000};
    static constexpr uint16_t kClock[] {0x0a00, 0x4000, 0, 0x4800, 0x0800, 0x5800, 0x1800};
    static constexpr uint8_t kDepths[] {16, 20, 24};
    static constexpr unsigned kRateCount = sizeof(kRates) / sizeof(kRates[0]);
    static constexpr unsigned kDepthCount = sizeof(kDepths) / sizeof(kDepths[0]);
    static constexpr unsigned kMaxChannels = 8;

    uint8_t rate;
    uint8_t depth;
    uint8_t channels;

    unsigned streamChannels() const { return (channels + 1U) & ~1U; }
    uint8_t width() const { return depth ? 32 : 16; }
    unsigned frameBytes() const { return streamChannels() * (width() / 8); }
    uint16_t format() const { return uint16_t(kClock[rate] | ((depth + 1U) << 4) | (streamChannels() - 1)); }
};

struct NVHDALayout {
    enum : uint8_t {
        Front = 1,
        LFE = 2,
        Center = 4,
        Surround = 8,
        RearCenter = 16,
        FrontCenterPair = 32,
        RearPair = 64
    };
    uint8_t allocation;
    uint8_t speakers;

    // The low two bits of CTA allocations 0x00–0x1f add LFE and center to a base arrangement.
    static NVHDALayout select(uint8_t available, unsigned channels) {
        if (channels == 2)
            return {0, Front};
        static constexpr NVHDALayout bases[] {
            {0x08, Front | Surround},
            {0x00, Front},
            {0x0c, Front | Surround | RearCenter},
            {0x10, Front | Surround | RearPair},
            {0x04, Front | RearCenter},
            {0x1c, Front | Surround | FrontCenterPair},
            {0x14, Front | FrontCenterPair},
            {0x18, Front | RearCenter | FrontCenterPair},
        };
        static constexpr uint8_t extras[] {0, 2, 1, 3};
        for (const auto &base : bases) {
            for (unsigned extra : extras) {
                const auto mask = uint8_t(base.speakers | (extra << 1));
                if ((mask & available) != mask)
                    continue;
                const unsigned pairs = mask & (Front | Surround | FrontCenterPair | RearPair);
                if (unsigned(__builtin_popcount(mask) + __builtin_popcount(pairs)) == channels)
                    return {uint8_t(base.allocation | extra), mask};
            }
        }
        return {};
    }
};

struct NVHDASink {
    static constexpr unsigned kMaxELD = 96;
    static constexpr unsigned kInfoFrameSize = 14;
    uint32_t display;
    uint32_t product;
    bool dp;
    char name[32];
    uint8_t speakers;
    uint8_t limits[NVHDAPCM::kRateCount][NVHDAPCM::kDepthCount];

    bool parse(const uint8_t *eld, unsigned size) {
        if (size < 20 || size > kMaxELD || (eld[0] >> 3) != 2)
            return false;
        const unsigned end = 4 + 4 * eld[2];
        const unsigned length = eld[4] & 31;
        const unsigned count = eld[5] >> 4;
        const unsigned transport = (eld[5] >> 2) & 3;
        if (end > size || 20 + length + 3 * count > end || transport > 1)
            return false;

        dp = transport == 1;
        speakers = eld[7] & 0x7f;
        __builtin_memset(limits, 0, sizeof(limits));
        // NVKMS emits an ELD without SADs only for CTA Basic Audio.
        static constexpr uint8_t basic[] {0x09, 0x07, 0x01};
        bool supported = false;
        for (unsigned i = 0; i < (count ? count : 1); ++i) {
            const auto *sad = count ? eld + 20 + length + 3 * i : basic;
            const auto channels = uint8_t(1 + (sad[0] & 7));
            if ((sad[0] >> 3) != 1 || channels < 2)
                continue;
            // Rates and depths are a Cartesian product only within a single LPCM descriptor.
            for (unsigned r = 0; r < NVHDAPCM::kRateCount; ++r) {
                if (!(sad[1] & (1U << r)))
                    continue;
                for (unsigned d = 0; d < NVHDAPCM::kDepthCount; ++d) {
                    if ((sad[2] & (1U << d)) && channels > limits[r][d]) {
                        limits[r][d] = channels;
                        supported = true;
                    }
                }
            }
        }
        if (!supported)
            return false;

        display = product = 0;
        for (unsigned i = 0; i < 4; ++i) {
            display |= uint32_t(eld[8 + i]) << (8 * i);
            product |= uint32_t(eld[16 + i]) << (8 * i);
        }
        unsigned n = 0;
        while (n < length && eld[20 + n] >= ' ' && eld[20 + n] <= '~') {
            name[n] = char(eld[20 + n]);
            ++n;
        }
        while (n && name[n - 1] == ' ')
            --n;
        name[n] = 0;
        return true;
    }

    bool sameOutput(const NVHDASink &other) const {
        return display == other.display &&
               product == other.product &&
               dp == other.dp &&
               speakers == other.speakers &&
               !__builtin_memcmp(limits, other.limits, sizeof(limits)) &&
               !__builtin_strcmp(name, other.name);
    }

    void infoFrame(uint8_t (&packet)[kInfoFrameSize], uint8_t channels, uint8_t allocation) const {
        // NVIDIA DP uses the HDMI checksum and channel offsets with a DP header.
        packet[0] = 0x84;
        packet[1] = dp ? 0x1b : 1;
        packet[2] = dp ? 0x44 : 10;
        packet[4] = channels - 1;
        packet[5] = packet[6] = 0;
        packet[7] = allocation;
        packet[3] = uint8_t(0 - packet[0] - packet[1] - packet[2] - packet[4] - packet[7]);
        for (unsigned i = 8; i < kInfoFrameSize; ++i)
            packet[i] = 0;
    }
};

struct NVHDAFormats {
    NVHDAPCM entries[NVHDAPCM::kRateCount * NVHDAPCM::kDepthCount * (NVHDAPCM::kMaxChannels - 1)];
    unsigned count;
    unsigned maxFrameBytes;
    unsigned preferred;

    bool configure(const NVHDASink &sink, uint32_t pcm, uint32_t pinCaps, uint32_t converterCaps) {
        auto channels = [](uint32_t caps) { return 1 + (caps & 1) + 2 * ((caps >> 13) & 7); };
        count = maxFrameBytes = preferred = 0;
        for (uint8_t c = 2; c <= NVHDAPCM::kMaxChannels; ++c) {
            const unsigned paired = (c + 1U) & ~1U;
            if (paired > channels(pinCaps) || paired > channels(converterCaps))
                break;
            if (!NVHDALayout::select(sink.speakers, c).speakers)
                continue;
            for (uint8_t r = 0; r < NVHDAPCM::kRateCount; ++r) {
                if (!(pcm & (1U << (4 + r))))
                    continue;
                for (uint8_t d = 0; d < NVHDAPCM::kDepthCount; ++d) {
                    if (sink.limits[r][d] < c || !(pcm & (1U << (17 + d))))
                        continue;
                    const NVHDAPCM format {r, d, c};
                    if (c == 2 && NVHDAPCM::kRates[r] == 48000 && d == 0)
                        preferred = count;
                    if (format.frameBytes() > maxFrameBytes)
                        maxFrameBytes = format.frameBytes();
                    entries[count++] = format;
                }
            }
        }
        return count != 0;
    }
};

#endif
