//
// NVVideoDecodeState.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoDecodeState.hpp"
#include "NVGeForce/NVVideoCapabilities.hpp"

#include "NVGeForce/NVVideoDecode.hpp"
#include "NVGeForce/NVVideoHEVCDecode.hpp"
#include "NVGeForce/NVVideoVP9Decode.hpp"
#include "NVGeForce/NVVideoAV1Decode.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"

template <typename Layout>
static bool describeOutput(NVVideoPlanes &planes,
                           const Layout &layout,
                           uint32_t slot,
                           uint32_t depth,
                           uint32_t frameWidth,
                           uint32_t frameHeight) {
    const size_t width = planes.surface->getWidth(), height = planes.surface->getHeight();
    if (!planes.matchesDepth(depth) ||
        width < 16 ||
        height < 16 ||
        width > kNVHEVCMaxDimension ||
        height > kNVHEVCMaxDimension)
        return false;
    NVVideoPlaneGeometry g {};
    g.surfaceWidth = static_cast<uint32_t>(width);
    g.surfaceHeight = static_cast<uint32_t>(height);
    g.copyWidth = width < frameWidth ? g.surfaceWidth : frameWidth;
    g.copyHeight = height < frameHeight ? g.surfaceHeight : frameHeight;
    g.bps = layout.bps;
    g.tiledPitch = layout.pitch;
    g.tiledOffset[0] = slot * layout.stride;
    g.tiledOffset[1] = g.tiledOffset[0] + layout.lumaBytes;
    g.tiledHeight[0] = layout.alignedH;
    g.tiledHeight[1] = layout.alignedH >> 1;
    return planes.describe(g);
}

template <typename Picture, typename Layout, typename Upload> class NVCodecState : public NVVideoDecodeState {
    virtual bool parse(uint8_t *stream, uint32_t bytes, uint32_t padded, bool first, uint32_t cls) = 0;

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
        return parse(stream, bytes, padded, first, cls);
    }

    bool validReport(const NVVideoBuffer &upload) const override {
        const auto *buffer = static_cast<const volatile Upload *>(upload.bytes());
        return buffer->completed == 1 && !buffer->status.error_status && !buffer->status.slice_header_error_code;
    }
};

class NVH264DecodeState final : public NVCodecState<NVH264Picture, NVH264Layout, NVVideoUpload> {
    NVH264Reference refs[17];
    uint32_t referenceSlots = 0;
    uint16_t widthMB, heightMB;
    uint8_t maxRefs;
    uint8_t recovery = 0;

    bool parse(uint8_t *, uint32_t, uint32_t, bool, uint32_t) override;
    NVGpfifoWireEntry pack(NVVideoBuffer &, const NVVideoBuffer &, uint32_t, uint32_t) override;
    uint8_t slot() const override { return picture.slot; }
    void commit() override;
    bool describe(NVVideoPlanes &planes) const override;
    bool validReport(const NVVideoBuffer &upload) const override {
        const auto *buffer = static_cast<const volatile NVVideoUpload *>(upload.bytes());
        return NVCodecState::validReport(upload) &&
               !buffer->status.mbs_in_error &&
               buffer->status.mbs_correctly_decoded == uint32_t(widthMB) * heightMB;
    }
};

class NVHevcDecodeState final : public NVCodecState<NVHEVCPicture, NVHEVCLayout, NVVideoHevcUpload> {
    NVHEVCSliceInfo slice;
    int32_t slotPoc[kNVHEVCMaxSlots];
    uint32_t referenceSlots = 0;
    uint16_t width, height;
    uint8_t depth, slots;

    bool parse(uint8_t *, uint32_t, uint32_t, bool, uint32_t) override;
    NVGpfifoWireEntry pack(NVVideoBuffer &, const NVVideoBuffer &, uint32_t, uint32_t) override;
    uint8_t slot() const override { return picture.slot; }
    void commit() override;
    bool describe(NVVideoPlanes &planes) const override {
        return describeOutput(planes, layout, picture.slot, depth, width, height);
    }
};

class NVVp9DecodeState final : public NVCodecState<NVVP9Picture, NVVP9Layout, NVVideoVp9Upload> {
    NVVP9Tracker tracker, next;
    NVVP9Frame frame;
    NVVP9Plan plan;
    uint32_t streamBytes;
    uint16_t width, height;
    uint8_t depth;

    bool parse(uint8_t *, uint32_t, uint32_t, bool, uint32_t) override;
    NVGpfifoWireEntry pack(NVVideoBuffer &, const NVVideoBuffer &, uint32_t, uint32_t) override;
    uint8_t slot() const override { return plan.slot; }
    void commit() override { tracker = next; }
    void finish(const NVVideoBuffer &dpb, bool blackwell) override;
    bool describe(NVVideoPlanes &planes) const override {
        return describeOutput(planes, layout, plan.slot, depth, frame.width, frame.height);
    }
};

class NVAv1DecodeState final : public NVCodecState<NVAV1Picture, NVAV1Layout, NVVideoAv1Upload> {
    NVAV1Tracker tracker, next;
    NVAV1Frame frame;
    NVAV1Plan plan;
    NVAV1GrainScratch grainScratch;
    uint32_t streamBytes = 0;
    uint16_t width = 0, height = 0;
    uint8_t depth = 8;

    bool parse(uint8_t *, uint32_t, uint32_t, bool, uint32_t) override;
    NVGpfifoWireEntry pack(NVVideoBuffer &, const NVVideoBuffer &, uint32_t, uint32_t) override;
    uint8_t slot() const override { return plan.slot; }
    uint8_t outputSlot() const override { return plan.outputSlot; }
    bool isShowExisting() const override { return plan.showExisting != 0; }
    void commit() override { tracker = next; }
    bool describe(NVVideoPlanes &planes) const override {
        return describeOutput(planes, layout, plan.outputSlot, depth, plan.outputWidth, plan.outputHeight);
    }
    bool validReport(const NVVideoBuffer &upload) const override {
        if (plan.showExisting)
            return true;
        const auto *buffer = static_cast<const volatile NVVideoAv1Upload *>(upload.bytes());
        return buffer->completed == 1U &&
               buffer->status.error_status == 0U &&
               buffer->status.slice_header_error_code == 0U;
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
    case kNVVideoCodecAV1:
        return sizeof(NVAV1Picture);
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
    case kNVVideoCodecAV1:
        return new NVAv1DecodeState();
    default:
        return nullptr;
    }
}

bool NVH264DecodeState::describe(NVVideoPlanes &planes) const {
    if (planes.surface->getWidth() != picture.width || planes.surface->getHeight() != picture.height)
        return false;
    NVVideoPlaneGeometry g {};
    g.surfaceWidth = g.copyWidth = picture.width;
    g.surfaceHeight = g.copyHeight = picture.height;
    g.bps = 1;
    g.tiledPitch = layout.pitch;
    for (unsigned i = 0; i < 2; ++i) {
        g.tiledOffset[i] = picture.slot * layout.stride + i * layout.luma;
        g.tiledHeight[i] = (16U * picture.heightMB) >> i;
    }
    return planes.describe(g);
}

NVGpfifoWireEntry NVH264DecodeState::pack(NVVideoBuffer &upload, const NVVideoBuffer &dpb, uint32_t, uint32_t number) {
    auto *buffer = static_cast<NVVideoUpload *>(upload.bytes());
    buffer->pack(picture, layout);
    const auto words = buffer->encode(picture, layout, upload.address(), dpb.address(), number);
    return {upload.address() + offsetof(NVVideoUpload, commands), words, 1};
}

NVGpfifoWireEntry NVHevcDecodeState::pack(NVVideoBuffer &upload, const NVVideoBuffer &dpb, uint32_t cls, uint32_t) {
    auto *buffer = static_cast<NVVideoHevcUpload *>(upload.bytes());
    buffer->pack(picture, layout);
    const auto words = buffer->encode(picture, layout, upload.address(), dpb.address(), nvVideoNeedsIntraTop(cls));
    return {upload.address() + offsetof(NVVideoHevcUpload, commands), words, 1};
}

bool NVH264DecodeState::parse(uint8_t *stream, uint32_t bytes, uint32_t, bool first, uint32_t) {
    if (!nvValidateH264(picture, stream, bytes, recovery))
        return false;
    if (first) {
        if (picture.refCount || !layout.derive(picture))
            return false;
        widthMB = picture.widthMB;
        heightMB = picture.heightMB;
        maxRefs = picture.maxRefs;
    } else if (picture.widthMB != widthMB || picture.heightMB != heightMB || picture.maxRefs != maxRefs)
        return false;
    for (unsigned i = 0; i < picture.refCount; i++) {
        const auto &r = picture.refs[i];
        const auto &prev = refs[r.slot];
        if (!(referenceSlots & (1U << r.slot)) ||
            prev.frameNum != r.frameNum ||
            prev.top != r.top ||
            prev.bottom != r.bottom)
            return false;
    }
    return true;
}

void NVH264DecodeState::commit() {
    // A non-IDR I-slice can omit live references. A non-reference write still replaces its slot.
    const uint32_t slot = 1U << picture.slot;
    recovery = nvH264NextRecovery(picture, recovery);
    if (picture.idr || !picture.refCount)
        referenceSlots = 0;
    if (picture.reference) {
        referenceSlots |= slot;
        refs[picture.slot] = NVH264Reference {picture.top, picture.bottom, picture.frameNum, picture.slot, 0};
    } else {
        referenceSlots &= ~slot;
    }
}

bool NVHevcDecodeState::parse(uint8_t *stream, uint32_t bytes, uint32_t, bool first, uint32_t cls) {
    if (!nvValidateHEVC(picture, stream, bytes, slice))
        return false;
    if (first) {
        if (!nvHEVCIrap(picture.nalType) || !layout.derive(picture, nvVideoNeedsIntraTop(cls)))
            return false;
        width = picture.width;
        height = picture.height;
        depth = picture.bitDepth;
        slots = picture.slotCount;
    } else if (picture.width != width ||
               picture.height != height ||
               picture.bitDepth != depth ||
               picture.slotCount != slots)
        return false;
    for (unsigned i = 0; i < kNVHEVCMaxSlots; i++) {
        if (((picture.refMask >> i) & 1U) && (!(referenceSlots & (1U << i)) || slotPoc[i] != picture.refPoc[i]))
            return false;
    }
    return true;
}

void NVHevcDecodeState::commit() {
    // A RASL picture may reference slots from before the CRA.
    if (nvHEVCIdr(picture.nalType))
        referenceSlots = 0;
    referenceSlots |= 1U << picture.slot;
    slotPoc[picture.slot] = picture.poc;
}

bool NVVp9DecodeState::parse(uint8_t *stream, uint32_t bytes, uint32_t padded, bool first, uint32_t cls) {
    if (!nvValidateVP9Picture(picture, bytes))
        return false;
    if (first) {
        if (!layout.derive(picture.sessionWidth, picture.sessionHeight, picture.bitDepth, nvVideoNeedsIntraTop(cls)))
            return false;
        width = picture.sessionWidth;
        height = picture.sessionHeight;
        depth = picture.bitDepth;
        tracker.reset();
    } else if (picture.sessionWidth != width || picture.sessionHeight != height || picture.bitDepth != depth) {
        return false;
    }
    const NVVP9Admit session {width, height, depth, nvVp9MinDimension(cls)};
    uint32_t tile = 0;
    if (!next.admit(picture, stream, bytes, tracker, session, frame, plan, tile))
        return false;
    streamBytes = bytes - tile;
    memmove(stream, stream + tile, streamBytes);
    memset(stream + streamBytes, 0, padded - streamBytes);
    return true;
}

NVGpfifoWireEntry NVVp9DecodeState::pack(NVVideoBuffer &upload, const NVVideoBuffer &dpb, uint32_t cls, uint32_t) {
    auto *buffer = static_cast<NVVideoVp9Upload *>(upload.bytes());
    auto *area = static_cast<uint8_t *>(dpb.bytes());
    const auto &l = layout;
    nvVP9PackProbs(*reinterpret_cast<nvdec_vp9EntropyProbs_t *>(area + l.probsOffset), next.state().fc, frame);
    memset(area + l.countsOffset, 0, sizeof(nvdec_vp9EntropyCounts_t));
    memset(area + l.tilesOffset, 0, 4096);
    nvVP9TileSizes(frame, reinterpret_cast<uint16_t *>(area + l.tilesOffset));
    if (plan.clearSeg)
        memset(area + l.segOffset[plan.segRead], 0, l.segBytes);
    buffer->pack(frame, next.state(), plan, l, streamBytes);
    const auto words = buffer->encode(plan,
                                      l,
                                      upload.address(),
                                      upload.address() + sizeof(NVVideoVp9Upload),
                                      dpb.address(),
                                      nvVideoNeedsIntraTop(cls));
    return {upload.address() + offsetof(NVVideoVp9Upload, commands), words, 1};
}

void NVVp9DecodeState::finish(const NVVideoBuffer &dpb, bool blackwell) {
    auto *area = static_cast<uint8_t *>(dpb.bytes());
    const auto &l = layout;
    const auto &f = frame;
    if (plan.extend) {
        uint8_t *base = area + plan.slot * l.stride;
        const unsigned aw = (f.width + 63U) & ~63U, ah = (f.height + 63U) & ~63U;
        nvVP9ExtendPlane(base, nvVP9GobKind(blackwell, l.bps), l.pitch, f.width, f.height, aw, ah, l.bps);
        nvVP9ExtendPlane(base + l.lumaBytes,
                         nvVP9GobKind(blackwell, 2 * l.bps),
                         l.pitch,
                         (f.width + 1) / 2,
                         (f.height + 1) / 2,
                         aw / 2,
                         ah / 2,
                         2 * l.bps);
    }
    if (nvVP9NeedsCounts(f))
        tracker.finish(f, *reinterpret_cast<const nvdec_vp9EntropyCounts_t *>(area + l.countsOffset));
}

bool NVAv1DecodeState::parse(uint8_t *stream, uint32_t bytes, uint32_t padded, bool first, uint32_t cls) {
    if (cls < 0xc7b0U || !nvValidateAV1Picture(picture, bytes))
        return false;
    if (first) {
        if (!layout.derive(picture.sessionWidth, picture.sessionHeight, picture.bitDepth))
            return false;
        width = picture.sessionWidth;
        height = picture.sessionHeight;
        depth = picture.bitDepth;
        tracker.reset();
    } else if (picture.sessionWidth != width || picture.sessionHeight != height || picture.bitDepth != depth) {
        return false;
    }
    const NVAV1Admit session {
        width, height, depth, static_cast<uint8_t>((picture.flags & kNVAV1FlagApplyFilmGrain) ? layout.displaySlots : 0U)};
    uint32_t tileBytes = 0;
    if (!next.admit(picture, stream, bytes, tracker, session, frame, plan, tileBytes))
        return false;
    streamBytes = tileBytes;
    if (streamBytes < padded)
        memset(stream + streamBytes, 0, padded - streamBytes);
    return true;
}

NVGpfifoWireEntry NVAv1DecodeState::pack(NVVideoBuffer &upload, const NVVideoBuffer &dpb, uint32_t, uint32_t) {
    auto *buffer = static_cast<NVVideoAv1Upload *>(upload.bytes());
    if (plan.showExisting) {
        memset(&buffer->status, 0, sizeof(buffer->status));
        buffer->completed = 1;
        return {0, 0, 0};
    }
    buffer->pack(frame, next.state(), plan, layout, streamBytes, grainScratch);
    const auto words =
        buffer->encode(plan, layout, upload.address(), upload.address() + sizeof(NVVideoAv1Upload), dpb.address());
    return {upload.address() + offsetof(NVVideoAv1Upload, commands), words, 1};
}
