//
// NVVideoDecodeState.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoDecodeState.hpp"
#include "NVGeForce/NVVideoCapabilities.hpp"
#include "NVGeForce/NVAccelerator.hpp"

#include "NVGeForce/NVVideoDecode.hpp"
#include "NVGeForce/NVVideoHEVCDecode.hpp"
#include "NVGeForce/NVVideoVP9Decode.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"

template <typename Layout, typename Picture>
static bool describeOutput(NVVideoPlanes &planes,
                           const Layout &layout,
                           uint32_t slot,
                           const Picture &picture,
                           uint32_t frameWidth,
                           uint32_t frameHeight) {
    const size_t width = planes.surface->getWidth(), height = planes.surface->getHeight();
    if (!planes.matchesDepth(picture.bitDepth) || width < 16 || height < 16 || !picture.matchesSurface(width, height))
        return false;
    NVVideoPlaneGeometry g {};
    g.surfaceWidth = static_cast<uint32_t>(width);
    g.surfaceHeight = static_cast<uint32_t>(height);
    g.copyWidth = frameWidth;
    g.copyHeight = frameHeight;
    g.bps = layout.bps;
    g.tiledPitch = layout.pitch;
    g.tiledOffset[0] = slot * layout.stride;
    g.tiledOffset[1] = g.tiledOffset[0] + layout.lumaBytes;
    g.tiledHeight[0] = layout.alignedH;
    g.tiledHeight[1] = layout.alignedH >> 1;
    return planes.describe(g);
}

template <typename Picture, typename Layout, typename Upload> class NVCodecState : public NVVideoDecodeState {
    virtual bool validate(uint32_t bytes, bool first, uint32_t cls) = 0;

protected:
    Picture picture {};
    Layout layout {};

    size_t uploadSize() const final { return sizeof(Upload); }
    uint64_t dpbBytes() const final { return layout.bytes; }

    bool load(const NVVideoRequest &request,
              const NVVideoResource &input,
              NVVideoBuffer &upload,
              uint32_t padded,
              bool first,
              uint32_t cls) final {
        auto *stream = static_cast<uint8_t *>(upload.bytes()) + sizeof(Upload);
        const uint32_t bytes = request.inputBytes - sizeof(Picture);
        if (!input.snapshot(request, &picture, sizeof(picture), stream))
            return false;
        memset(stream + bytes, 0, padded - bytes);
        return validate(bytes, first, cls);
    }

    bool validReport(const NVVideoBuffer &upload, uint32_t codec) const override {
        const auto *buffer = static_cast<const volatile Upload *>(upload.bytes());
        const auto &status = buffer->status;
        if (buffer->completed == 1 && !status.error_status && !status.slice_header_error_code)
            return true;
        NVGFX_LOG("NVDEC codec %u report: completed %u, error 0x%x, slice header 0x%x",
                  codec,
                  buffer->completed,
                  status.error_status,
                  status.slice_header_error_code);
        return false;
    }
};

class NVH264DecodeState final : public NVCodecState<NVH264Picture, NVH264Layout, NVVideoUpload> {
    uint16_t widthMB, heightMB;
    uint8_t maxRefs;
    bool app8 = false;

    bool validate(uint32_t, bool, uint32_t) override;
    NVGpfifoWireEntry pack(NVVideoBuffer &, const NVVideoBuffer &, uint32_t, uint32_t) override;
    uint8_t slot() const override { return picture.slot; }
    bool describe(NVVideoPlanes &planes) const override;
    bool validReport(const NVVideoBuffer &upload, uint32_t codec) const override {
        const auto *buffer = static_cast<const volatile NVVideoUpload *>(upload.bytes());
        if (!NVCodecState::validReport(upload, codec))
            return false;
        const auto &status = buffer->status;
        const uint32_t expected = uint32_t(widthMB) * heightMB;
        // App 8 can report only the cycle count for a completed frame.
        const bool decoded = app8 ? status.mbs_correctly_decoded != 0 || status.cycle_count != 0
                                  : status.mbs_correctly_decoded == expected;
        if (!status.mbs_in_error && decoded)
            return true;
        NVGFX_LOG("NVDEC H.264 macroblocks: decoded %u of %u, errors %u, cycles %u",
                  status.mbs_correctly_decoded,
                  expected,
                  status.mbs_in_error,
                  status.cycle_count);
        return false;
    }
};

class NVHevcDecodeState final : public NVCodecState<NVHEVCPicture, NVHEVCLayout, NVVideoHevcUpload> {
    uint16_t width, height;
    uint8_t depth, slots;

    bool validate(uint32_t, bool, uint32_t) override;
    NVGpfifoWireEntry pack(NVVideoBuffer &, const NVVideoBuffer &, uint32_t, uint32_t) override;
    uint8_t slot() const override { return picture.slot; }
    bool describe(NVVideoPlanes &planes) const override {
        if (!describeOutput(planes, layout, picture.slot, picture, picture.visibleWidth(), picture.visibleHeight()))
            return false;
        for (unsigned i = 0; i < 2; ++i) {
            planes.blits[i].tiledOriginXBytes = picture.cropLeft * layout.bps;
            planes.blits[i].tiledOriginYEl = picture.cropTop >> i;
        }
        return true;
    }
};

class NVVp9DecodeState final : public NVCodecState<NVVP9Picture, NVVP9Layout, NVVideoVp9Upload> {
    uint32_t streamBytes;
    uint16_t width, height;
    uint8_t depth;

    bool validate(uint32_t, bool, uint32_t) override;
    NVGpfifoWireEntry pack(NVVideoBuffer &, const NVVideoBuffer &, uint32_t, uint32_t) override;
    uint8_t slot() const override { return picture.plan.slot; }
    bool needsCounts() const override { return picture.plan.needsCounts; }
    void finish(const NVVideoBuffer &dpb, bool blackwell, uint8_t *counts) override;
    bool describe(NVVideoPlanes &planes) const override {
        return describeOutput(planes, layout, picture.plan.slot, picture, picture.frame.width, picture.frame.height);
    }
};

size_t NVVideoDecodeState::headerSize(uint32_t codec) {
    switch (codec) {
    case kNVVideoCodecH264:
        return sizeof(NVH264Picture);
    case kNVVideoCodecHEVC:
        return sizeof(NVHEVCPicture);
    case kNVVideoCodecVP9:
        return sizeof(NVVP9Picture);
    default:
        return 0;
    }
}

NVVideoDecodeState *NVVideoDecodeState::create(uint32_t codec) {
    switch (codec) {
    case kNVVideoCodecH264:
        return new NVH264DecodeState();
    case kNVVideoCodecHEVC:
        return new NVHevcDecodeState();
    case kNVVideoCodecVP9:
        return new NVVp9DecodeState();
    default:
        return nullptr;
    }
}

bool NVH264DecodeState::describe(NVVideoPlanes &planes) const {
    if (!picture.matchesSurface(planes.surface->getWidth(), planes.surface->getHeight()))
        return false;
    NVVideoPlaneGeometry g {};
    g.surfaceWidth = static_cast<uint32_t>(planes.surface->getWidth());
    g.surfaceHeight = static_cast<uint32_t>(planes.surface->getHeight());
    g.copyWidth = picture.width;
    g.copyHeight = picture.height;
    g.bps = 1;
    g.tiledPitch = layout.pitch;
    for (unsigned i = 0; i < 2; ++i) {
        g.tiledOffset[i] = picture.slot * layout.stride + i * layout.luma;
        g.tiledHeight[i] = (16U * picture.heightMB) >> i;
    }
    return planes.describe(g);
}

NVGpfifoWireEntry NVH264DecodeState::pack(NVVideoBuffer &upload,
                                          const NVVideoBuffer &dpb,
                                          uint32_t cls,
                                          uint32_t number) {
    auto *buffer = static_cast<NVVideoUpload *>(upload.bytes());
    app8 = nvVideoUsesNewH264(cls);
    buffer->pack(picture, layout, cls);
    const auto words = buffer->encode(picture, layout, upload.address(), dpb.address(), number, cls);
    return {upload.address() + offsetof(NVVideoUpload, commands), words, 1};
}

NVGpfifoWireEntry NVHevcDecodeState::pack(NVVideoBuffer &upload, const NVVideoBuffer &dpb, uint32_t cls, uint32_t) {
    auto *buffer = static_cast<NVVideoHevcUpload *>(upload.bytes());
    buffer->pack(picture, layout, cls);
    const auto words = buffer->encode(picture, layout, upload.address(), dpb.address(), cls);
    return {upload.address() + offsetof(NVVideoHevcUpload, commands), words, 1};
}

bool NVH264DecodeState::validate(uint32_t bytes, bool first, uint32_t cls) {
    if (!picture.validBounds(bytes))
        return false;
    if (first) {
        widthMB = picture.widthMB;
        heightMB = picture.heightMB;
        maxRefs = picture.maxRefs;
    }
    return picture.widthMB == widthMB &&
           picture.heightMB == heightMB &&
           picture.maxRefs == maxRefs &&
           layout.derive(picture, cls);
}

bool NVHevcDecodeState::validate(uint32_t bytes, bool first, uint32_t cls) {
    if (!picture.validBounds(bytes))
        return false;
    if (first) {
        width = picture.width;
        height = picture.height;
        depth = picture.bitDepth;
        slots = picture.slotCount;
        return layout.derive(picture, cls);
    }
    return picture.width == width &&
           picture.height == height &&
           picture.bitDepth == depth &&
           picture.slotCount == slots;
}

bool NVVp9DecodeState::validate(uint32_t bytes, bool first, uint32_t cls) {
    if (!picture.validBounds(bytes, nvVp9MinDimension(cls)))
        return false;
    const auto &f = picture.frame;
    if (nvVideoNeedsCfScratch(cls) && f.tileColsLog2 && (1U << f.tileColsLog2) * 4 > (f.width + 63U) / 64)
        return false;
    streamBytes = bytes;
    if (first) {
        width = picture.sessionWidth;
        height = picture.sessionHeight;
        depth = picture.bitDepth;
        return layout.derive(width, height, depth, cls);
    }
    return picture.sessionWidth == width && picture.sessionHeight == height && picture.bitDepth == depth;
}

NVGpfifoWireEntry NVVp9DecodeState::pack(NVVideoBuffer &upload, const NVVideoBuffer &dpb, uint32_t cls, uint32_t) {
    auto *buffer = static_cast<NVVideoVp9Upload *>(upload.bytes());
    auto *area = static_cast<uint8_t *>(dpb.bytes());
    const auto &l = layout;
    const auto &plan = picture.plan;
    memcpy(area + l.probsOffset, &picture.probs, sizeof(picture.probs));
    memset(area + l.countsOffset, 0, sizeof(nvdec_vp9EntropyCounts_t));
    memset(area + l.tilesOffset, 0, 4096);
    nvVP9TileSizes(picture.frame, reinterpret_cast<uint16_t *>(area + l.tilesOffset));
    if (plan.clearSeg)
        memset(area + l.segOffset[plan.segRead], 0, l.segBytes);
    buffer->pack(picture, l, streamBytes, cls);
    const auto words =
        buffer->encode(plan, l, upload.address(), upload.address() + sizeof(NVVideoVp9Upload), dpb.address(), cls);
    return {upload.address() + offsetof(NVVideoVp9Upload, commands), words, 1};
}

void NVVp9DecodeState::finish(const NVVideoBuffer &dpb, bool blackwell, uint8_t *counts) {
    auto *area = static_cast<uint8_t *>(dpb.bytes());
    const auto &l = layout;
    const auto &f = picture.frame;
    const auto &plan = picture.plan;
    if (plan.extend) {
        uint8_t *base = area + plan.slot * l.stride;
        const unsigned aw = (f.width + 63U) & ~63U, ah = (f.height + 63U) & ~63U;
        nvVP9ExtendPlane(base, blackwell ? nvVideoGobKind(l.bps) : 0, l.pitch, f.width, f.height, aw, ah, l.bps);
        nvVP9ExtendPlane(base + l.lumaBytes,
                         blackwell ? nvVideoGobKind(2 * l.bps) : 0,
                         l.pitch,
                         (f.width + 1) / 2,
                         (f.height + 1) / 2,
                         aw / 2,
                         ah / 2,
                         2 * l.bps);
    }
    if (counts)
        memcpy(counts, area + l.countsOffset, sizeof(nvdec_vp9EntropyCounts_t));
}
