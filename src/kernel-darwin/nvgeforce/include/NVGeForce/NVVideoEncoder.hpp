//
// NVVideoEncoder.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoencoder_hpp
#define nvgeforce_nvvideoencoder_hpp

#include "NVVideoEncodeLayout.hpp"
#include <nvidia/classes/clc9b7.h>
#define NV_NVENC_8_2 1
#include <nvidia/video/nvenc_drv.h>
#undef NV_NVENC_8_2

struct NVEncodeAvcCf {
    uint8_t prefix[offsetof(nvenc_h264_drv_pic_setup_s, half_scaled_outputpic_cfg)];
    uint32_t partitionControl;
    nvenc_h264_surface_cfg_s halfScaledOutput;
    uint32_t timer, extension;
    uint8_t referenceKinds, inputKinds;
    uint8_t reserved[0x300 - 0x20a];
};

static_assert(offsetof(NVEncodeAvcCf, partitionControl) == 0x1dc &&
              offsetof(NVEncodeAvcCf, halfScaledOutput) == 0x1e0 &&
              offsetof(NVEncodeAvcCf, timer) == 0x200 &&
              offsetof(NVEncodeAvcCf, extension) == 0x204 &&
              offsetof(NVEncodeAvcCf, referenceKinds) == 0x208 &&
              offsetof(NVEncodeAvcCf, inputKinds) == 0x209);
static_assert(sizeof(nvenc_h264_drv_pic_setup_s) == 0x200 &&
              sizeof(NVEncodeAvcCf) == 0x300 &&
              sizeof(nvenc_h265_drv_pic_setup_s) == 0x400);
static_assert(offsetof(nvenc_h265_drv_pic_setup_s, sps_data) == 0x64 &&
              offsetof(nvenc_h265_drv_pic_setup_s, reserved) == 0x310);
static_assert(sizeof(nvenc_h264_me_control_s) <= 256 &&
              sizeof(nvenc_h264_md_control_s) <= 256 &&
              sizeof(nvenc_h265_md_control_s) <= 256 &&
              sizeof(nvenc_h265_quant_control_s) <= 256);
static_assert(offsetof(nvenc_pic_stat_s, bitstream_start_pos) == 32 &&
              offsetof(nvenc_h265_pic_stat_s, bitstream_start_pos) == 32);

struct NVEncodeSetup {
    alignas(256) uint8_t data[65536];
    uint32_t commands[96];
    uint32_t completed;

    template <typename T> T &at(uint32_t off) { return *reinterpret_cast<T *>(data + off); }

    static void initializeRate(nvenc_persistent_state_s &s, const NVEncodePicture &p);
    uint32_t pack(const NVEncodePicture &p,
                  const NVEncodeLayout &l,
                  uint32_t cls,
                  uint64_t base,
                  uint32_t frame,
                  uint32_t number,
                  uint32_t idrID = 0,
                  uint64_t vram = 0,
                  NVEncodeHistory history = NVEncodeHistory {},
                  uint64_t tiled = 0);

private:
    static void setupAvcQuantization(nvenc_h264_quant_control_s &q);
    template <typename T> static void rateControl(T &r, const NVEncodePicture &p, const NVVideoEncodeClass &policy);
    static void avcRateControl(nvenc_h264_rc_s &r, uint32_t mb, uint32_t number);
    template <typename T>
    static void common(T &s, const NVEncodePicture &p, const NVEncodeLayout &l, const NVVideoEncodeClass &policy);
    static void setupAvcMotion(nvenc_h264_me_control_s *me, bool p);
    static void setupAvcModes(nvenc_h264_md_control_s *md, bool p, bool high);
    static void setupHevcMotion(nvenc_h264_me_control_s *me);
    static void setupHevcModes(nvenc_h265_md_control_s *md, const NVVideoEncodeClass &policy);
    static void setupHevcQuantization(nvenc_h265_quant_control_s *q);
    void avc(const NVEncodePicture &p,
             const NVEncodeLayout &l,
             const NVVideoEncodeClass &policy,
             uint32_t number,
             uint32_t idrID);
    void hevc(const NVEncodePicture &p, const NVEncodeLayout &l, const NVVideoEncodeClass &policy, uint32_t number);
    uint32_t methodsC4B7(const NVEncodePicture &p,
                         const NVEncodeLayout &l,
                         uint64_t base,
                         uint64_t vram,
                         uint64_t input,
                         uint32_t number,
                         uint32_t payload,
                         uint32_t recon);
    uint32_t methodsC9B7(const NVEncodePicture &p,
                         const NVEncodeLayout &l,
                         uint64_t base,
                         uint64_t vram,
                         uint64_t input,
                         uint32_t frame,
                         uint32_t recon);
    void inputMethods(uint32_t &n, uint64_t input, uint32_t chromaOffset);
    uint32_t finishMethods(uint32_t n, uint64_t base, uint32_t payload);
    void method(uint32_t &n, uint32_t reg, uint32_t value);
};

static_assert(sizeof(NVEncodeSetup) <= 0x20000);
static_assert(offsetof(NVEncodeSetup, commands) == 0x10000);
static_assert(offsetof(nvenc_h264_drv_pic_setup_s, gpTimer_timeout_val) == 0x1fc);
static_assert(offsetof(nvenc_h265_drv_pic_setup_s, gpTimer_timeout_val) == 0x30c);
static_assert(sizeof(nvenc_pic_stat_s) == 128 && sizeof(nvenc_h265_pic_stat_s) == 128);

class NVEncodeReport {
    uint32_t start = 0;
    uint32_t hardware = 0;
    uint32_t firmware = 0;

    template <typename T>
    bool read(const void *data,
              const NVEncodePicture &picture,
              NVEncodeLayoutID layout,
              uint32_t index,
              uint32_t bound,
              NVEncodeResult &result) {
        T status {};
        memcpy(&status, data, sizeof(status));
        hardware = status.error_status;
        firmware = status.ucode_error_status;
        start = status.bitstream_start_pos;
        const bool hevc = picture.codec == kNVVideoCodecHEVC;
        const bool negative = hevc && picture.depth == 10 && status.avgQP >= 0xfff4;
        const uint32_t bytes = status.total_bit_count / 8;
        if (status.picture_index != index ||
            (hardware & 1U) ||
            firmware ||
            status.num_slices > 1 ||
            (status.avgQP > 51 && !negative) ||
            !bytes ||
            (status.total_bit_count & 7) ||
            start >= bound ||
            bytes > bound - start ||
            bytes > picture.capacity)
            return false;
        if (layout == NVEncodeLayoutID::Tu10x) {
            if (hardware != 2 ||
                status.pic_type != (picture.idr ? 3 : 0) ||
                status.num_slices != 1 ||
                start != tuStart(picture) ||
                bytes < (hevc ? 6U : 5U) ||
                status.last_valid_byte_offset != (hevc ? 0U : bytes))
                return false;
            // CABAC zero words can extend the output beyond the coded slice.
            if (hevc ? status.type1_bit_count != 0
                     : (!status.type1_bit_count || status.type1_bit_count > status.total_bit_count - 32))
                return false;
        }
        result = NVEncodeResult {bytes, status.total_intra_cost, status.avgQP | (negative ? 0xffff0000U : 0U)};
        return true;
    }

public:
    static uint32_t tuStart(const NVEncodePicture &p) { return p.codec == kNVVideoCodecHEVC ? 255U : 0U; }
    uint32_t offset() const { return start; }
    uint32_t error() const { return hardware; }
    uint32_t ucodeError() const { return firmware; }
    bool parse(const void *data,
               const NVEncodePicture &p,
               NVEncodeLayoutID layout,
               uint32_t index,
               uint32_t bound,
               NVEncodeResult &out) {
        if (p.codec == kNVVideoCodecHEVC)
            return read<nvenc_h265_pic_stat_s>(data, p, layout, index, bound, out);
        return p.codec == kNVVideoCodecH264 && read<nvenc_pic_stat_s>(data, p, layout, index, bound, out);
    }
};

#endif
