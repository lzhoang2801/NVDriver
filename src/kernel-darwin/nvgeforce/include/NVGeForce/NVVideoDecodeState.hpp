//
// NVVideoDecodeState.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideodecodestate_hpp
#define nvgeforce_nvvideodecodestate_hpp

#include "NVVideoResources.hpp"

class NVVideoDecodeState {
protected:
    NVVideoDecodeState() = default;

public:
    virtual ~NVVideoDecodeState() = default;
    NVVideoDecodeState(const NVVideoDecodeState &) = delete;
    NVVideoDecodeState &operator=(const NVVideoDecodeState &) = delete;

    static NVVideoDecodeState *create(uint32_t codec);
    static size_t headerSize(uint32_t codec);
    virtual size_t uploadSize() const = 0;
    virtual uint64_t dpbBytes() const = 0;
    virtual uint8_t slot() const = 0;
    virtual uint8_t outputSlot() const { return slot(); }
    virtual bool isShowExisting() const { return false; }
    virtual bool load(const NVVideoRequest &request,
                      const NVVideoResource &input,
                      NVVideoBuffer &upload,
                      uint32_t padded,
                      bool first,
                      uint32_t cls) = 0;
    virtual bool describe(NVVideoPlanes &planes) const = 0;
    virtual NVGpfifoWireEntry pack(NVVideoBuffer &upload, const NVVideoBuffer &dpb, uint32_t cls, uint32_t number) = 0;
    virtual void commit() = 0;
    virtual bool validReport(const NVVideoBuffer &upload) const = 0;
    virtual void finish(const NVVideoBuffer &, bool) {}
};

#endif
