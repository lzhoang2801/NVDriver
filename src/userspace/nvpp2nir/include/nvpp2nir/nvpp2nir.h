//
// nvpp2nir.h
// NVPP2Nak - Apple OpenGL PPStream -> Mesa NIR -> Mesa NAK compiler
//

#ifndef NVPP2NIR_NVPP2NIR_H
#define NVPP2NIR_NVPP2NIR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvair2nir/nvair2nir.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NVPPCompiler NVPPCompiler;

typedef enum NVPPStage {
    NVPP_STAGE_UNKNOWN = 0,
    NVPP_STAGE_VERTEX = 1,
    NVPP_STAGE_FRAGMENT = 2,
    NVPP_STAGE_GEOMETRY = 3,
    NVPP_STAGE_TESS_CTRL = 4,
    NVPP_STAGE_TESS_EVAL = 5,
} NVPPStage;

typedef struct NVPPShaderResult {
    bool ok;
    NVPPStage stage;
    uint8_t sm;
    uint8_t num_gprs;
    uint32_t num_instrs;
    uint32_t slm_size;
    bool writes_depth;
    uint32_t sph[32];
    const uint8_t *code;
    uint32_t code_size;
    const char *asm_str;
    const char *nir_str;
    char error_msg[256];
} NVPPShaderResult;

NVPPCompiler *nvpp_compiler_create(const NVAirDeviceDesc *desc);
void nvpp_compiler_destroy(NVPPCompiler *compiler);

// Compile an Apple PPStreamToken binary stream directly to NVIDIA SASS via Mesa NIR + NAK.
NVPPShaderResult *nvpp_compile_ppstream(NVPPCompiler *compiler,
                                        const uint32_t *ppstream_words,
                                        size_t word_count,
                                        bool dump_nir,
                                        bool dump_asm);

void nvpp_shader_result_destroy(NVPPShaderResult *result);

// Compile built-in fullscreen-triangle GPU blit VS + FS (zero Metal, pure NIR->NAK)
bool nvpp_compile_blit_shaders(NVPPCompiler *compiler,
                               NVPPShaderResult **out_vs,
                               NVPPShaderResult **out_fs);

#ifdef __cplusplus
}
#endif

#endif // NVPP2NIR_NVPP2NIR_H
