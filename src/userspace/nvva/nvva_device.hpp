//
// nvva_device.hpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvva_device_hpp
#define nvva_device_hpp

#include <mutex>
#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurface.h>

#include <NVGeForce/NVVideoCapabilities.hpp>
#include "nvva_h264.hpp"
#include <NVGeForce/NVVideoEncode.hpp>
#include <NVGeForce/NVVideoHEVC.hpp>
#include <NVGeForce/NVVideoVP9.hpp>
#include <NVGeForce/NVVideoAV1.hpp>

struct NVVAFrame {
    uint32_t frameNum, slices;
    int32_t top, bottom;
};

class NVVADevice {
    io_service_t service = 0;
    void *device = nullptr;
    void *shared = nullptr;
    void *context = nullptr;
    void *input = nullptr;
    struct Surface {
        Surface() = default;
        Surface(const Surface &) = delete;
        Surface &operator=(const Surface &) = delete;
        ~Surface();

        IOSurfaceRef surface = nullptr;
        void *planes[2] {};
        uint64_t lastUse = 0;

        void release();
    };
    Surface surfaces[kNVVideoOutputCount];
    uint64_t side = 0, events = 0;
    uint32_t resetGeneration = 0;
    uint64_t submitted = 0, retired = 0;

    const volatile uint64_t *event(unsigned index) const;

    Surface *bindSurface(IOSurfaceRef surface);
    template <typename Picture>
    bool decodePicture(uint32_t codec,
                       const Picture &picture,
                       const uint8_t *data,
                       size_t length,
                       IOSurfaceRef surface,
                       uint64_t &ticket);
    std::mutex fenceLock;
    bool retire(uint64_t ticket, bool *busy = nullptr);
    bool drain();
    bool pending(uint64_t ticket) const { return ticket > retired && ticket <= submitted; }
    bool wait(uint64_t ticket) const;
    bool ensureRoom();
    bool launch(uint16_t op, uint32_t codec, uint32_t bytes, IOSurfaceRef surface, uint64_t &ticket);
    bool stage(size_t size);
    void close();
    bool openContext(io_service_t selected);
    bool submit() const;

public:
    NVVADevice() = default;
    NVVADevice(const NVVADevice &) = delete;
    NVVADevice &operator=(const NVVADevice &) = delete;
    ~NVVADevice();
    static uint32_t decodeMask(io_service_t service, uint32_t *decodeClass = nullptr);
    static bool supportsDecode(io_service_t service);
    static uint32_t encodeMask(io_service_t service, uint32_t *encodeClass = nullptr);
    bool open(io_service_t selected);
    bool encode(
        NVEncodePicture &picture, IOSurfaceRef surface, const uint8_t *&data, NVEncodeResult &result, uint64_t &ticket);
    bool decodeSurface(NVVAH264 &parser,
                       const uint8_t *data,
                       size_t length,
                       IOSurfaceRef surface,
                       const NVVAFrame &expected,
                       uint64_t &ticket);
    bool decodeHevc(
        const NVHEVCPicture &picture, const uint8_t *stream, size_t length, IOSurfaceRef surface, uint64_t &ticket);
    bool decodeVp9(
        const NVVP9Picture &picture, const uint8_t *frame, size_t length, IOSurfaceRef surface, uint64_t &ticket);
    bool decodeAv1(
        const NVAV1Picture &picture, const uint8_t *frame, size_t length, IOSurfaceRef surface, uint64_t &ticket);
    bool finish(uint64_t ticket, std::unique_lock<std::mutex> &guard, bool *busy) {
        if (!busy && pending(ticket)) {
            // Pin the slot before dropping the driver lock. Reuse also takes this lock.
            std::unique_lock fence(fenceLock);
            guard.unlock();
            const bool ok = wait(ticket);
            fence.unlock();
            guard.lock();
            if (!ok)
                return false;
        }
        return retire(ticket, busy);
    }
};

#endif
