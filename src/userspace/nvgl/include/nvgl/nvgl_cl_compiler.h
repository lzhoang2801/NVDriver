//
// nvgl_cl_compiler.h
// NVGLDriver - Native zero-Metal OpenCL 1.2 compiler (libGPUCompiler.dylib -> AIR -> nvair2nir -> SASS)
//

#ifndef NVGL_CL_COMPILER_H
#define NVGL_CL_COMPILER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvair2nir/nvair2nir.h"

#ifdef __cplusplus
extern "C" {
#endif

// OpenCL 1.2 cl_kernel_arg_address_qualifier values
#define NVGL_CL_ARG_ADDR_PRIVATE  0x119Au
#define NVGL_CL_ARG_ADDR_GLOBAL   0x119Bu
#define NVGL_CL_ARG_ADDR_LOCAL    0x119Cu
#define NVGL_CL_ARG_ADDR_CONSTANT 0x119Du

// OpenCL 1.2 cl_kernel_arg_access_qualifier values
#define NVGL_CL_ARG_ACCESS_READ_ONLY  0x11A0u
#define NVGL_CL_ARG_ACCESS_WRITE_ONLY 0x11A1u
#define NVGL_CL_ARG_ACCESS_READ_WRITE 0x11A2u
#define NVGL_CL_ARG_ACCESS_NONE       0x11A3u

// OpenCL 1.2 cl_kernel_arg_type_qualifier bitmask values
#define NVGL_CL_ARG_TYPE_NONE     0u
#define NVGL_CL_ARG_TYPE_CONST    (1u << 0)
#define NVGL_CL_ARG_TYPE_RESTRICT (1u << 1)
#define NVGL_CL_ARG_TYPE_VOLATILE (1u << 2)

typedef enum NVGLCLArgKind {
    NVGL_CL_ARG_BUFFER = 0,
    NVGL_CL_ARG_SCALAR = 1,
    NVGL_CL_ARG_LOCAL = 2,
    NVGL_CL_ARG_IMAGE = 3,
    NVGL_CL_ARG_SAMPLER = 4,
} NVGLCLArgKind;

typedef struct NVGLCLKernelArgMeta {
    char name[128];
    char type_name[128];
    uint32_t address_qualifier; // CL_KERNEL_ARG_ADDRESS_GLOBAL=0x119B, LOCAL=0x119C, CONSTANT=0x119D, PRIVATE=0x119A
    uint32_t access_qualifier;  // READ_ONLY=0x11A0, WRITE_ONLY=0x11A1, READ_WRITE=0x11A2, NONE=0x11A3
    uint32_t type_qualifier;    // NONE=0, CONST=1, RESTRICT=2, VOLATILE=4
    uint32_t kind;              // NVGLCLArgKind
    uint32_t byte_size;         // for scalar/struct by-value args
    uint32_t slot;              // root cbuf / texture / sampler / local slot from AIR layout
} NVGLCLKernelArgMeta;

typedef struct NVGLCLKernelInfo {
    char name[128];             // stripped of __entry_ prefix
    char air_entry_name[144];   // __entry_<name>
    uint32_t num_args;
    uint32_t reqd_work_group_size[3];
    bool has_reqd_work_group_size;
    NVGLCLKernelArgMeta args[64];
} NVGLCLKernelInfo;

bool nvgl_cl_compiler_available(void);

bool nvgl_cl_compile_source_to_bc(const char *source,
                                  size_t source_len,
                                  const char *const *headers,
                                  const char *const *header_names,
                                  size_t num_headers,
                                  const char *user_options,
                                  uint8_t **out_bc,
                                  size_t *out_bc_size,
                                  char **out_log);

bool nvgl_cl_link_bc_to_metallib(const uint8_t *const *bc_objs,
                                 const size_t *bc_sizes,
                                 size_t num_objs,
                                 const char *user_options,
                                 uint8_t **out_mtlb,
                                 size_t *out_mtlb_size,
                                 char **out_log);

bool nvgl_cl_build_source_to_metallib(const char *source,
                                      size_t source_len,
                                      const char *const *headers,
                                      const char *const *header_names,
                                      size_t num_headers,
                                      const char *user_options,
                                      uint8_t **out_mtlb,
                                      size_t *out_mtlb_size,
                                      char **out_log);

bool nvgl_cl_inspect_metallib(const uint8_t *mtlb,
                              size_t mtlb_size,
                              NVGLCLKernelInfo **out_kernels,
                              uint32_t *out_count);

NVAirStatus nvgl_cl_compile_kernel_to_sass(NVAirCompiler *nvair,
                                           const uint8_t *mtlb,
                                           size_t mtlb_size,
                                           const char *kernel_name,
                                           const uint16_t wg_override[3],
                                           bool nonuniform_dispatch,
                                           bool disable_smem_scratch,
                                           uint16_t max_threads_override,
                                           bool zero_global_offset,
                                           uint64_t scalar_arg_mask,
                                           const char *cache_dir,
                                           NVAirShaderResult **out_result);

void nvgl_cl_free(void *ptr);

#ifdef __cplusplus
}
#endif

#endif // NVGL_CL_COMPILER_H
