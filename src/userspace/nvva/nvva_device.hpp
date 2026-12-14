//
// nvva_device.hpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvva_device_hpp
#define nvva_device_hpp

#include <CoreVideo/CVPixelBuffer.h>
#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurface.h>

#include <NVGeForce/NVVideoCodecs.hpp>
#include "nvva_h264.hpp"
#include <NVGeForce/NVVideoEncode.hpp>
#include <NVGeForce/NVVideoHEVC.hpp>
#include <NVGeForce/NVVideoVP9.hpp>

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
    struct Output {
        IOSurfaceRef surface = nullptr;
        void *planes[2] {};
        uint64_t lastUse = 0;

        void release();
    };
    Output outputs[kNVVideoOutputCount];
    uint64_t side = 0, events = 0;
    uint32_t resetGeneration = 0;
    uint64_t submitted = 0, retired = 0;

    const volatile uint64_t *event(unsigned index) const;

    Output *bindOutput(IOSurfaceRef surface, uint32_t width, uint32_t height);
    bool ensureRoom();
    bool launch(NVVideoDecode &request, IOSurfaceRef surface, uint32_t width, uint32_t height, uint64_t &ticket);
    bool stage(size_t size);
    void close();
    bool openContext(io_service_t selected);
    bool submit() const;

public:
    NVVADevice() = default;
    NVVADevice(const NVVADevice &) = delete;
    NVVADevice &operator=(const NVVADevice &) = delete;
    ~NVVADevice();
    static uint32_t decodeMask(io_service_t service);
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
    bool decodeHevc(const NVHEVCPicture &picture,
                    const uint8_t *stream,
                    size_t length,
                    IOSurfaceRef surface,
                    uint64_t &ticket);
    bool decodeVp9(const NVVP9Picture &picture,
                   const uint8_t *frame,
                   size_t length,
                   IOSurfaceRef surface,
                   uint64_t &ticket);
    bool drain();
    bool pending(uint64_t ticket) const { return ticket > retired && ticket <= submitted; }
    bool wait(uint64_t ticket) const;
    bool retire(uint64_t ticket);
};

#endif
