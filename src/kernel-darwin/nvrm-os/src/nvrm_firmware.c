//
// nvrm_firmware.c
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>

#define NV_FIRMWARE_FOR_NAME(name) name
#include <nv.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
_Alignas(16) static const unsigned char gsp_tu10x[] = {
#embed "gsp_tu10x.bin"
};
_Alignas(16) static const unsigned char ucodes_tu10x[] = {
#embed "ucodes_tu10x.bin"
};
_Alignas(16) static const unsigned char gsp_ga10x[] = {
#embed "gsp_ga10x.bin"
};
_Alignas(16) static const unsigned char ucodes_ga10x[] = {
#embed "ucodes_ga10x.bin"
};
#pragma clang diagnostic pop

static const struct {
    const char *name;
    const void *data;
    NvU32 size;
} firmware[] = {
    {"gsp_tu10x", gsp_tu10x, sizeof(gsp_tu10x)},
    {"ucodes_tu10x", ucodes_tu10x, sizeof(ucodes_tu10x)},
    {"gsp_ga10x", gsp_ga10x, sizeof(gsp_ga10x)},
    {"ucodes_ga10x", ucodes_ga10x, sizeof(ucodes_ga10x)},
};

const void *NV_API_CALL nv_get_firmware(nv_state_t *nv,
                                        nv_firmware_type_t fw_type,
                                        nv_firmware_chip_family_t fw_chip_family,
                                        const void **fw_buf,
                                        NvU32 *fw_size) {
    (void)nv;
    if (fw_buf == NULL || fw_size == NULL) {
        return NULL;
    }
    *fw_buf = NULL;
    *fw_size = 0;

    const char *name = nv_firmware_for_chip_family(fw_type, fw_chip_family);
    for (size_t i = 0; i < NV_ARRAY_ELEMENTS(firmware); ++i) {
        if (strcmp(name, firmware[i].name) == 0) {
            *fw_buf = firmware[i].data;
            *fw_size = firmware[i].size;
            return *fw_buf;
        }
    }
    return NULL;
}

void NV_API_CALL nv_put_firmware(const void *fw_handle) { (void)fw_handle; }
