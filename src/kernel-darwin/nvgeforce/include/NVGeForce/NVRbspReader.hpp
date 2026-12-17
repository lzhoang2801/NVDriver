//
// NVRbspReader.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvrbspreader_hpp
#define nvgeforce_nvrbspreader_hpp

#include <stddef.h>
#include <stdint.h>

class NVRbspReader {
    const uint8_t *data;
    size_t size;
    uint64_t consumed = 0;
    unsigned zeros = 0;
    uint8_t current = 0;
    unsigned left = 0;
    bool valid = true;

public:
    NVRbspReader(const uint8_t *p, size_t n) : data(p), size(n) {}
    bool hasPayload() const { return (size || left) && !trailing(); }
    uint64_t position() const { return consumed; }
    bool ok() const { return valid; }
    uint32_t read(unsigned n) {
        if (!valid || n > 32) {
            valid = false;
            return 0;
        }
        uint32_t v = 0;
        const unsigned count = n;
        while (n--) {
            if (!left) {
                if (zeros == 2 && size && *data <= 3) {
                    if (*data != 3 || size < 2 || data[1] > 3) {
                        valid = false;
                        return 0;
                    }
                    ++data;
                    --size;
                    zeros = 0;
                }
                if (!size) {
                    valid = false;
                    return 0;
                }
                current = *data++;
                --size;
                zeros = current ? 0 : zeros + 1;
                left = 8;
            }
            v = (v << 1) | ((current >> --left) & 1U);
        }
        consumed += count;
        return v;
    }
    uint32_t ue(uint32_t limit) {
        unsigned n = 0;
        while (valid && !read(1)) {
            if (++n > 31) {
                valid = false;
                return 0;
            }
        }
        if (!valid)
            return 0;
        const uint64_t value = (1ULL << n) - 1 + read(n);
        if (!valid || value > limit) {
            valid = false;
            return 0;
        }
        return static_cast<uint32_t>(value);
    }
    int32_t se(int32_t low, int32_t high) {
        const int32_t v = static_cast<int32_t>(ue(0x3fffffff));
        const int32_t s = (v & 1) ? (v + 1) / 2 : -v / 2;
        if (s < low || s > high) {
            valid = false;
            return 0;
        }
        return s;
    }
    bool trailing() const {
        if (!left)
            return size == 1 && *data == 0x80;
        return !size && (current & ((1U << left) - 1U)) == (1U << (left - 1));
    }
};

#endif
