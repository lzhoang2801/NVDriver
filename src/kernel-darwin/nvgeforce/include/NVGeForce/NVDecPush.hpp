//
// NVDecPush.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvdecpush_hpp
#define nvgeforce_nvdecpush_hpp

#include <stdint.h>
#include <nvidia/classes/clc5b0.h>

static constexpr uint32_t kNVDecSetScratchOffset = 0x4dc;
static constexpr uint64_t kNVDecD1Extension = 0x03fc0000ffffffffULL;

class NVDecPush {
    uint32_t *words;
    uint32_t count = 0;
    const uint32_t capacity;

public:
    template <size_t N> explicit NVDecPush(uint32_t (&buffer)[N]) : words(buffer), capacity(N) {}

    static uint32_t address(uint64_t va) { return static_cast<uint32_t>(va >> 8); }
    void emit(uint32_t value) {
        if (count < capacity)
            words[count] = value;
        ++count;
    }
    void method(uint32_t offset, uint32_t size) { emit((1U << 29) | (size << 16) | (4U << 13) | (offset >> 2)); }
    void write(uint32_t offset, uint32_t value) {
        method(offset, 1);
        emit(value);
    }
    uint32_t finish(uint64_t done) {
        // Order the host stamp after NVDEC has flushed the picture and report.
        write(NVC5B0_EXECUTE, 0);
        method(NVC5B0_SEMAPHORE_A, 3);
        emit(static_cast<uint32_t>(done >> 32));
        emit(static_cast<uint32_t>(done));
        emit(1);
        write(NVC5B0_SEMAPHORE_D, 0);
        emit((1U << 29) | (5U << 16) | (0x5cU >> 2));
        emit(static_cast<uint32_t>(done));
        emit(static_cast<uint32_t>(done >> 32));
        emit(1);
        emit(0);
        emit(3U | (1U << 12));
        return count <= capacity ? count : 0;
    }
};

#endif
