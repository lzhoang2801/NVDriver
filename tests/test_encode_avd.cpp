#include "nvva_avd.hpp"
#include <cassert>

using namespace nvva::avd;

static uint32_t surfaceFormat, surfaceWidth, surfaceHeight;

NVVADevice::~NVVADevice() = default;
bool NVVADevice::open(io_service_t) { return true; }
bool NVVADevice::wait(uint64_t) const { return false; }
bool NVVADevice::retire(uint64_t ticket) { return ticket && ticket <= retired; }
bool NVVADevice::encode(
    NVEncodePicture &p, IOSurfaceRef surface, const uint8_t *&data, NVEncodeResult &result, uint64_t &ticket) {
    static const uint8_t slice[] = {0, 0, 0, 1, 0x65, 0xab};
    assert(surface && p.idr && p.width == surfaceWidth && p.height == surfaceHeight);
    assert(p.capacity <= 4095 && p.capacity > 3500);
    if (surfaceWidth == 1366) {
        assert(nvTu10xSupported(p) && p.level == (p.codec == kNVVideoCodecH264 ? 42U : 120U));
        assert(p.qp == (p.depth == 10 ? uint32_t(-6) : 27U));
    } else
        assert(p.qp == 26);
    p.reference = kNVEncodeNoRef;
    assert(nvEncodeValidate(p, p.codec, 0, nullptr, surfaceWidth == 1366 ? 0xc4b7 : 0xc9b7));
    data = slice;
    result = {sizeof(slice), 900, p.qp};
    ticket = retired = ++submitted;
    return true;
}

static void pools(bool hevc, uint32_t depth, bool tu) {
    const uint32_t cls = tu ? 0xc4b7 : 0xc9b7;
    Driver d(11, nvVideoImplementedEncodeMask(tu ? NVRM_ARCH_TURING : NVRM_ARCH_ADA, cls), cls);
    surfaceWidth = tu ? 1366 : 640;
    surfaceHeight = tu ? 768 : 360;
    surfaceFormat = depth == 10 ? 'x420' : '420v';
    FunctionRequest r {};
    r.kind = 0x20;
    r.selector = hevc ? hevcEncodeSelector : avcEncodeSelector;
    r.width = tu ? 1408 : surfaceWidth;
    r.height = tu ? 768 : 368;
    r.input.code = depth == 10 ? 'x420' : 'NV12';
    r.input.layout = 5;
    r.pixelFormat = 'rawb';
    r.outputLayout = 1;
    const Function *fn = reinterpret_cast<Function *>(&r);
    void *handle = nullptr;
    Contexts request {{1, &fn}, &handle};
    ContextInit init {&request, nullptr};
    auto disabled = std::make_unique<Driver>(11, nvVideoImplementedEncodeMask(NVRM_ARCH_TURING, 0xc5b7));
    assert(Driver::createContexts(disabled.get(), &init) == UnsupportedContext);
    assert(!handle && !init.caps && !disabled->device && !disabled->encoding);
    r.next = &r;
    assert(Driver::createContexts(&d, &init) == UnsupportedContext);
    r.next = nullptr;
    r.width = 0;
    assert(Driver::createContexts(&d, &init) == UnsupportedContext);
    r.width = tu ? 1408 : surfaceWidth;
    if (!hevc) {
        r.input.code = 'x420';
        assert(Driver::createContexts(&d, &init) == UnsupportedContext);
        r.input.code = 'NV12';
    }
    assert(Driver::createContexts(&d, &init) == Success && handle && init.caps && d.encoding && d.encodeDepth == depth);
    uint8_t *addresses[2] {};
    StreamPool pool {hevc ? 0U : 22U, 0, 4096, raw, 33, addresses};
    assert(Driver::allocateStream(&d, &pool) == Invalid);
    pool.count = hevc ? 1 : 2;
    assert(Driver::allocateStream(&d, &pool) == Success && addresses[0]);
    assert(Driver::allocateStream(&d, &pool) == Invalid);
    if (!hevc) {
        assert(addresses[1] == addresses[0] + 4096);
        void *ptr = nullptr;
        Pixel pixel {raw, 0, {}, &ptr};
        PixelPool slots {14, 0, r.width, r.height, 1, &pixel};
        assert(Driver::allocatePixels(&d, &slots) == Success && pixel.planes == 1 && ptr);
        const size_t blocks = size_t((r.width + 15) / 16) * ((r.height + 15) / 16);
        memset(static_cast<uint8_t *>(ptr) + 0x1c, 0x33, blocks * 64);
        assert(Driver::allocatePixels(&d, &slots) == Invalid);
        assert(Driver::freePixels(&d, 14) == Success);
    }
    uint32_t stats[88] {}, ctrl[27] {}, sps[10] {}, pps[4] {}, nal[4] {}, slice[6] {};
    const uint32_t *slices[] = {slice};
    ctrl[4] = tu ? (depth == 10 ? uint32_t(-6) : 27U) : 26U;
    sps[1] = 77;
    sps[9] = 42;
    pps[3] = 1;
    nal[3] = 5;
    slice[5] = 2;
    AvcEncodePayload avc {};
    avc.pool = 22;
    avc.index = 1;
    avc.capacity = 4096;
    avc.sps = sps;
    avc.pps = pps;
    avc.nal = nal;
    avc.slices = 1;
    avc.slice = slices;
    avc.controls = ctrl;
    avc.stats = stats;
    HevcEncodePayload h {};
    h.nal = 19;
    h.slices = 1;
    h.slice = slice;
    h.controls = ctrl;
    h.stats = stats;
    avc.surface = h.surface = reinterpret_cast<IOSurfaceRef>(uintptr_t(1));
    Command command {
        {r.kind, r.selector, 0}, handle, hevc ? static_cast<void *>(&h) : static_cast<void *>(&avc), nullptr, nullptr};
    uint64_t token = 0;
    if (tu && !hevc) {
        sps[1] = 66;
        assert(d.submitEncode(command, token) == UnsupportedContext && !token);
        sps[1] = 77;
    }
    assert(d.submitEncode(command, token) == Success && token);
    assert(d.submitEncode(command, token) == Invalid);
    assert(stats[15] == 900);
    if (hevc)
        assert(h.write == 6 && addresses[0][4] == 0x65);
    else
        assert(avc.write > 6 && addresses[1][4] == 0x67 && stats[27] == 8 * avc.write);
    Query query {token, 0, 1, 0, 0};
    List<Query> queries {1, &query};
    assert(Driver::query(&d, &queries) == Success && query.status == 1);
    assert(Driver::query(&d, &queries) == Invalid);
    assert(Driver::freeStream(&d, pool.pool) == Success);
    List<void *> handles {1, &handle};
    assert(Driver::deleteContexts(&d, &handles) == Success && !d.encoding && !d.device);
}

size_t IOSurfaceGetWidth(IOSurfaceRef) { return surfaceWidth; }
size_t IOSurfaceGetHeight(IOSurfaceRef) { return surfaceHeight; }
OSType IOSurfaceGetPixelFormat(IOSurfaceRef) { return surfaceFormat; }

int main() {
    for (bool tu : {false, true}) {
        pools(false, 8, tu);
        pools(true, 8, tu);
        pools(true, 10, tu);
    }
}
