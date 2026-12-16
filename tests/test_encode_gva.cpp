#include "nvva_avd.hpp"
#include <CoreMedia/CMFormatDescription.h>
#include <cassert>
#include <cstdio>

using namespace nvva::avd;

static constexpr io_service_t testService = 41;
static uint32_t format, cls, calls, retains;
static NVEncodePicture encoded;
static const uint8_t idr[] = {0, 0, 0, 1, 0x26, 1, 0xac, 0xe0, 0x88, 0x80};
static const uint8_t inter[] = {0, 0, 0, 1, 0x02, 1, 0xda, 0x80};

static void checkParameterSets(const uint8_t *headers, size_t size) {
    const uint8_t *sets[3] {};
    size_t sizes[3] {}, count = 0;
    for (size_t pos = 0; pos + 6 <= size; ++pos) {
        if (memcmp(headers + pos, "\0\0\0\1", 4))
            continue;
        assert(count < 3 && (headers[pos + 4] >> 1) == 32 + count);
        if (count)
            sizes[count - 1] = headers + pos - sets[count - 1];
        sets[count++] = headers + pos + 4;
    }
    assert(count == 3);
    sizes[2] = headers + size - sets[2];
    CMVideoFormatDescriptionRef description = nullptr;
    assert(!CMVideoFormatDescriptionCreateFromHEVCParameterSets(nullptr, count, sets, sizes, 4, nullptr, &description));
    const auto dimensions = CMVideoFormatDescriptionGetDimensions(description);
    assert(dimensions.width == 854 && dimensions.height == 478);
    CFRelease(description);
}

kern_return_t IOObjectRetain(io_object_t s) {
    assert(s == testService);
    ++retains;
    return KERN_SUCCESS;
}
kern_return_t IOObjectRelease(io_object_t s) {
    assert(s == testService && retains);
    --retains;
    return KERN_SUCCESS;
}
CFTypeRef IORegistryEntryCreateCFProperty(io_registry_entry_t, CFStringRef, CFAllocatorRef, IOOptionBits) {
    return nullptr;
}
size_t IOSurfaceGetWidth(IOSurfaceRef) { return 854; }
size_t IOSurfaceGetHeight(IOSurfaceRef) { return 478; }
OSType IOSurfaceGetPixelFormat(IOSurfaceRef) { return format; }

NVVADevice::~NVVADevice() = default;
uint32_t NVVADevice::decodeMask(io_service_t) { return kNVVideoCodecHEVC; }
uint32_t NVVADevice::encodeMask(io_service_t s, uint32_t *out) {
    assert(s == testService);
    *out = cls;
    return nvVideoImplementedEncodeMask(cls == 0xc9b7 ? NVRM_ARCH_ADA : NVRM_ARCH_TURING, cls);
}
bool NVVADevice::open(io_service_t s) { return s == testService; }
bool NVVADevice::wait(uint64_t) const { return false; }
bool NVVADevice::retire(uint64_t ticket) { return ticket && ticket <= retired; }
bool NVVADevice::decodeSurface(NVVAH264 &, const uint8_t *, size_t, IOSurfaceRef, const NVVAFrame &, uint64_t &) {
    return false;
}
bool NVVADevice::decodeHevc(const NVHEVCPicture &, const uint8_t *, size_t, IOSurfaceRef, uint64_t &) { return false; }
bool NVVADevice::decodeVp9(const NVVP9Picture &, const uint8_t *, size_t, IOSurfaceRef, uint64_t &) { return false; }
bool NVVADevice::encode(
    NVEncodePicture &p, IOSurfaceRef surface, const uint8_t *&data, NVEncodeResult &result, uint64_t &ticket) {
    assert(surface && p.codec == kNVVideoCodecHEVC && p.width == 854 && p.height == 478);
    assert(p.idr == (calls == 0) && p.qp == (p.idr ? 20 : 26));
    p.reference = p.idr ? kNVEncodeNoRef : (submitted - 1) & 1;
    assert(nvEncodeValidate(p, kNVVideoCodecHEVC, submitted, submitted ? &encoded : nullptr, cls));
    encoded = p;
    data = p.idr ? idr : inter;
    result = {uint32_t(p.idr ? sizeof(idr) : sizeof(inter)), 777, p.qp};
    ticket = retired = ++submitted;
    ++calls;
    return true;
}

static void replay(uint32_t pixel, uint32_t gpu, uint32_t block) {
    calls = 0;
    format = pixel;
    cls = gpu;
    const bool ten = pixel == 'x420' || pixel == 'xf20';
    Input in {0, &testService, UINT32_MAX, {}};
    Table *t = nullptr;
    Reply reply {};
    assert(AVD_CreateAVDAccelerator(&t, &in, &reply) == Success && t && reply.caps);
    Driver *d = nullptr;
    DriverCreate create {1, t};
    assert(t->create(&d, &create) == Invalid && !d);
    create.index = UINT32_MAX;
    if (!gpu) {
        assert(t->create(&d, &create) == Invalid && !d);
        assert(AVD_DestroyAVDAccelerator(t) == Success && !retains);
        return;
    }
    assert(t->create(&d, &create) == Success && d && retains == 2);
    const FunctionCaps *cap = nullptr;
    for (uint32_t i = 0; i < reply.caps->functions.count; ++i) {
        auto *candidate = reply.caps->functions.items[i];
        if (candidate->function.kind == 0x20 && candidate->function.selector == 0x1000)
            cap = candidate;
    }
    assert(cap && !cap->next && cap->inputCount == 2 && cap->outputCount == 1);
    assert(matches(cap->inputs[0], nv12) && matches(cap->inputs[1], x420) && matches(cap->outputs[0], raw));
    FunctionRequest r {};
    r.kind = 0x20;
    r.selector = 0x1000;
    r.width = 864;
    r.height = 480;
    r.input = cap->inputs[0];
    r.pixelFormat = 'rawb';
    r.outputLayout = 1;
    const Function *fn = reinterpret_cast<const Function *>(&r);
    void *handle = nullptr;
    Contexts contexts {{1, &fn}, &handle};
    ContextInit init {&contexts, nullptr};
    r.selector = 0x800;
    assert(t->createContexts(d, &init) == UnsupportedContext && !handle);
    r.selector = 0x1000;
    assert(t->createContexts(d, &init) == Success && handle && init.caps);

    void *map = nullptr;
    Pixel record {raw, 0, {}, &map};
    const uint32_t cells = ((r.width + block - 1) / block) * ((r.height + block - 1) / block);
    PixelPool qp {27, 0, cells * 4, 1, 1, &record};
    ++qp.width;
    assert(t->allocatePixels(d, &qp) == Invalid && !map);
    --qp.width;
    assert(t->allocatePixels(d, &qp) == Success && map && record.planes == 1);
    assert(t->allocatePixels(d, &qp) == Invalid);
    memset(map, 0x11, qp.width);
    uint32_t me[32] {};
    ContextParam param {cap->function, handle, 1, me};
    List<ContextParam> params {1, &param};
    assert(t->setContext(d, &params) == Success);
    param.key = 2;
    assert(t->setContext(d, &params) == Invalid);

    uint8_t *buffer = nullptr;
    StreamPool pool {0, 0, r.width * r.height * 8, raw, 1, &buffer};
    assert(t->allocateStream(d, &pool) == Success && buffer);
    HevcEncodePayload h {};
    uint32_t stats[0x160 / 4] {0x4004}, ctrl[0x54 / 4] {}, slice[0x850 / 4] {};
    h.surface = reinterpret_cast<IOSurfaceRef>(uintptr_t(1));
    h.recon = reinterpret_cast<IOSurfaceRef>(uintptr_t(2));
    h.read = h.write = pool.size - 13;
    h.nal = 20;
    h.temporalPlusOne = 1;
    h.slice = slice;
    h.slices = 1;
    h.controls = ctrl;
    h.stats = stats;
    slice[5] = 2;
    ctrl[1] = 3;
    ctrl[2] = 27;
    ctrl[4] = 20;
    Command command {cap->function, handle, &h, nullptr, nullptr};
    const Command *ptr = &command;
    List<const Command *> commands {1, &ptr};
    uint64_t token = 0;
    List<uint64_t> tokens {1, &token};
    const auto submit = [&] {
        assert(t->schedule(d, &commands, &tokens) == Success && token);
        Query q {token, 0, 1, 0, 0};
        List<Query> queries {1, &q};
        assert(t->query(d, &queries) == Success && q.status == 1 && !q.detail);
        assert(t->query(d, &queries) == Invalid);
        assert(stats[15] == 777 && h.read != h.write);
    };
    submit();
    assert(encoded.depth == (ten ? 10 : 8) && encoded.profile == (ten ? 2 : 1));
    uint8_t headers[512] {};
    const auto n = encodeHeaders(encoded, pixel == '420f' || pixel == 'xf20', headers, sizeof(headers), cls);
    assert(n > 16 && headers[4] == 64 && encoded.capacity == pool.size - n - 1);
    checkParameterSets(headers, n);
    assert(h.write == n + sizeof(idr) - 13);
    for (uint32_t i = 0; i < n; ++i)
        assert(buffer[(h.read + i) % pool.size] == headers[i]);
    assert(!memcmp(buffer + h.write - sizeof(idr), idr, sizeof(idr)));

    h.poc = 1;
    h.nal = 1;
    h.l0[0] = {0, 0, 1, 0, h.recon};
    h.recon = reinterpret_cast<IOSurfaceRef>(uintptr_t(3));
    h.reconPoc = 1;
    h.read = h.write;
    slice[5] = 1;
    ctrl[4] = 26;
    format = ten ? '420v' : 'x420';
    assert(t->schedule(d, &commands, &tokens) == Invalid && !token && calls == 1);
    format = pixel;
    submit();
    const auto start = h.read, end = h.write;
    assert(end == start + sizeof(inter) && !memcmp(buffer + start, inter, sizeof(inter)));
    h.read = end;
    ctrl[4] = 31;
    stats[15] = 0;
    submit();
    assert(calls == 2 && h.read == start && h.write == end && !encoded.nonReference);
    h.read = end;
    h.poc = 2;
    h.nal = 0;
    h.l0[0] = {1, 1, 1, 0, h.recon};
    h.recon = reinterpret_cast<IOSurfaceRef>(uintptr_t(4));
    h.reconPoc = 2;
    ctrl[4] = 26;
    slice[5] = 0;
    assert(t->schedule(d, &commands, &tokens) == Invalid && !token && calls == 2);
    slice[5] = 1;
    submit();
    assert(calls == 3 && h.read == end && h.write == end + sizeof(inter) && encoded.nonReference);
    assert(t->freeStream(d, 0) == Success);
    assert(t->freePixels(d, 27) == Success);
    List<void *> handles {1, &handle};
    assert(t->deleteContexts(d, &handles) == Success);
    assert(t->destroy(d) == Success && AVD_DestroyAVDAccelerator(t) == Success && !retains);
}

int main() {
    replay('420v', 0, 64);
    for (auto gpu : {0xc4b7, 0xc9b7}) {
        replay('420v', gpu, 64);
        replay('420f', gpu, 32);
        replay('x420', gpu, 64);
        replay('xf20', gpu, 32);
    }
    puts("GVA HEVC AVD replay passed for Main and Main10");
}
