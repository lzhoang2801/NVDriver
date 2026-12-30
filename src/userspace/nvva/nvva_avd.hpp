//
// nvva_avd.hpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvva_avd_hpp
#define nvva_avd_hpp

#include "nvva_avd_abi.hpp"
#include "nvva_device.hpp"
#include "nvva_encode.hpp"
#include "nvva_hevc.hpp"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>

namespace nvva::avd {

enum Status { Success = 0, Failed = 1, Invalid = 5, NoMemory = 7, UnsupportedContext = 10 };
static constexpr uint32_t renderer = 0x1040008;
static constexpr uint32_t engineID = 0;
static constexpr Format raw {'rawb', 1}, nv12 {'NV12', 5}, x420 {'x420', 5}, f420 {'420f', 5}, xf20 {'xf20', 5};
static constexpr uint32_t hevcSelector = 0x800;
static constexpr uint32_t vp9Selector = 0x1000;

static constexpr uint32_t avcSelector = 0x200;
static constexpr uint32_t avcStreamPool = 0x16;
static constexpr uint32_t macroblockPool = 14;
static constexpr uint32_t hevcQpPool = 27;

inline uint32_t streamStride(uint32_t bytes) { return (bytes + 4095U) & ~4095U; }

inline bool matches(Format a, Format b) { return a.code == b.code && a.layout == b.layout; }

inline bool isTransfer(const Function &f) { return f.kind == 2 && f.selector == 0x10 && f.engine == engineID; }

inline uint32_t decodeCodec(const Function &function) {
    if (function.kind != 1 || function.engine != engineID)
        return 0;
    switch (function.selector) {
    case avcSelector:
        return kNVVideoCodecH264;
    case hevcSelector:
        return kNVVideoCodecHEVC;
    case vp9Selector:
        return kNVVideoCodecVP9;
    default:
        return 0;
    }
}

inline uint32_t pixelDepth(Format format) {
    if (format.layout != nv12.layout)
        return 0;
    if (format.code == nv12.code || format.code == f420.code || format.code == '420v')
        return 8;
    if (format.code == x420.code || format.code == xf20.code)
        return 10;
    return 0;
}

inline bool validHevcSize(uint32_t width, uint32_t height) {
    return width >= 48 &&
           width <= kNVHEVCMaxDimension &&
           height >= 16 &&
           height <= kNVHEVCMaxDimension &&
           !((width | height) & 1U);
}

struct Catalog {
    Engine engine {engineID, "NVDEC"};
    const Engine *engines[1] {&engine};
    FunctionCaps output {{0x10, 1, engineID}, {UINT64_MAX, UINT64_MAX}, 1, {nv12}, 1, {nv12}, nullptr};
    FunctionCaps decode {{1, avcSelector, engineID}, {}, 1, {raw}, 1, {nv12}, &output};
    // QT0 negotiates NV12 output separately even when the decode command already supplies the surface.
    FunctionCaps transfer {{2, 0x10, engineID}, {UINT64_MAX, UINT64_MAX}, 1, {nv12}, 1, {nv12}, nullptr};
    FunctionCaps hevc {
        {1, hevcSelector, engineID}, {0x2d000000, 0x2d000000}, 1, {raw}, 4, {nv12, x420, f420, xf20}, nullptr};
    FunctionCaps vp9 {
        {1, vp9Selector, engineID}, {0x2d000000, 0x2d000000}, 1, {raw}, 4, {nv12, x420, f420, xf20}, nullptr};
    FunctionCaps encodeAvc {
        {0x20, avcEncodeSelector, engineID}, {UINT64_MAX, UINT64_MAX}, 1, {nv12}, 1, {raw}, nullptr};
    FunctionCaps encodeHevc {
        {0x20, hevcEncodeSelector, engineID}, {UINT64_MAX, UINT64_MAX}, 2, {nv12, x420}, 1, {raw}, nullptr};
    const FunctionCaps *roots[6] {};
    Capabilities caps {{1, engines}, {0, roots}};

    explicit Catalog(uint32_t mask, uint32_t encodeMask = 0) {
        uint32_t n = 0;
        if (mask & kNVVideoCodecH264) {
            roots[n++] = &decode;
            roots[n++] = &transfer;
        }
        if (mask & kNVVideoCodecHEVC)
            roots[n++] = &hevc;
        if (mask & kNVVideoCodecVP9)
            roots[n++] = &vp9;
        if (encodeMask & kNVVideoCodecH264)
            roots[n++] = &encodeAvc;
        if (encodeMask & kNVVideoCodecHEVC)
            roots[n++] = &encodeHevc;
        caps.functions.count = n;
    }
    Catalog(const Catalog &) = delete;
    Catalog &operator=(const Catalog &) = delete;
};

struct Accelerator {
    Table table {};
    io_service_t service = 0;
    uint32_t mask = 0;
    Catalog catalog;

    uint32_t encodeMask, encodeClass, vp9Minimum;
    explicit Accelerator(uint32_t decodeMask, uint32_t enc, uint32_t cls, uint32_t decodeClass)
        : mask(decodeMask),
          catalog(decodeMask, enc),
          encodeMask(enc),
          encodeClass(cls),
          vp9Minimum(nvVp9MinDimension(decodeClass)) {}

    ~Accelerator() {
        if (service)
            IOObjectRelease(service);
    }
};

template <typename T> class Scratch {
    std::unique_ptr<T[]> storage;
    size_t capacity = 0;

public:
    bool reserve(size_t n) {
        if (n <= capacity)
            return true;
        if (n > SIZE_MAX / sizeof(T))
            return false;
        std::unique_ptr<T[]> next(new (std::nothrow) T[n]);
        if (!next)
            return false;
        storage = std::move(next);
        capacity = n;
        return true;
    }

    void reset() {
        storage.reset();
        capacity = 0;
    }
    T *data() { return storage.get(); }
    size_t size() const { return capacity; }
};

class LastHevc {
    IOSurfaceID input = 0, recon = 0;
    int32_t poc = 0;
    uint32_t read = 0, write = 0, cost = 0;
    uint64_t ticket = 0;

public:
    void reset() { *this = LastHevc {}; }
    void remember(const HevcEncodePayload &p, uint32_t start, uint32_t frameCost, uint64_t id) {
        input = IOSurfaceGetID(p.surface);
        recon = p.recon ? IOSurfaceGetID(p.recon) : 0;
        poc = p.poc;
        read = start;
        write = static_cast<uint32_t>(p.write);
        cost = frameCost;
        ticket = id;
    }
    bool retry(HevcEncodePayload &p, uint64_t &id) const {
        if (!input ||
            !recon ||
            !p.recon ||
            p.poc != poc ||
            p.read != write ||
            IOSurfaceGetID(p.surface) != input ||
            IOSurfaceGetID(p.recon) != recon)
            return false;
        p.read = read;
        p.stats[0] = 0;
        p.stats[15] = cost;
        id = ticket;
        return true;
    }
};

struct Completion {
    Completion() = default;
    Completion(const Completion &) = delete;
    Completion &operator=(const Completion &) = delete;
    uint64_t token = 0, ticket = 0;
    IOSurfaceRef surface = nullptr;

    void release() {
        if (surface)
            CFRelease(surface);
        surface = nullptr;
        token = ticket = 0;
    }
    ~Completion() { release(); }
};

class Driver {
    Catalog catalog;
    uint32_t mask = 0;
    io_service_t service = 0;
    std::mutex lock;
    std::mutex queryLock;
    std::unique_ptr<NVVADevice> device;
    NVVAH264 parser;
    NVVAHEVC hevc;
    std::unique_ptr<NVHEVCPicture> hevcPicture;
    Scratch<uint8_t> hevcStream;
    Scratch<NVVAHevcSlice> hevcSlices;
    uint32_t codec = 0;
    uint32_t decodeWidth = 0, decodeHeight = 0, decodeDepth = 0;
    uint32_t contextCount = 0;
    uint8_t *stream = nullptr;
    uint32_t bytes = 0;
    uint32_t width = 0, height = 0, count = 0;
    static constexpr unsigned poolLimit = 32;
    static constexpr unsigned listLimit = 2 * poolLimit;
    void *mbData[poolLimit] {};
    Completion pending[poolLimit];
    uint64_t serial = 0, expired = 0;
    uint64_t failures[listLimit] {};
    unsigned failureCursor = 0;

    uint32_t encodeMask, encodeClass, encodeDepth = 0, streamPool = 0, streamCount = 0;
    bool encoding = false;
    bool gvaHevc = false;
    std::unique_ptr<uint32_t[]> qpMap;
    LastHevc lastHevc;
    uint32_t vp9Minimum = 0;

public:
    explicit Driver(uint32_t m, uint32_t enc, uint32_t cls, uint32_t minimum)
        : catalog(m, enc), mask(m), encodeMask(enc), encodeClass(cls), vp9Minimum(minimum) {}

    ~Driver();

    static int create(Driver **out, const DriverCreate *in);
    static int destroy(Driver *d);
    static int createContexts(Driver *d, ContextInit *init);
    static int deleteContexts(Driver *d, const List<void *> *contexts);
    static int streamInfo(Driver *d, StreamInfo *info);
    static int allocateStream(Driver *d, StreamPool *pool);
    static int freeStream(Driver *d, uint32_t pool);
    static int pixelInfo(Driver *d, PixelInfo *info);
    static int allocatePixels(Driver *d, PixelPool *pool);
    static int freePixels(Driver *d, uint32_t pool);
    static int schedule(Driver *d, const List<const Command *> *commands, List<uint64_t> *tokens);
    static int query(Driver *d, List<Query> *queries);
    static int setContext(Driver *d, void *arg);
    static int unsupported(Driver *, void *);
    static int setDriver(Driver *d, const List<Parameter> *params);
    static int getDriver(Driver *d, List<Parameter> *params);

private:
    int queryOne(Query &q, std::unique_lock<std::mutex> &guard);
    int submitCommand(const Command &c, uint64_t &token);
    int transfer(Transfer t, uint64_t &token);
    int submitEncode(const Command &c, uint64_t &token);
    static int allocateHevcPixels(Driver *d, PixelPool *pool);
    Completion *availableCompletion();
    void releaseMbData();
    int submit(const Picture &pic, const Output &out, uint64_t &token);
    int submitHevc(const HevcPicture &pic, uint64_t &token);
    int submitVp9(const Vp9Picture &pic, uint64_t &token);
};

}

#endif
