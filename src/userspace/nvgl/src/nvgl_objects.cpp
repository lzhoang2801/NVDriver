//
// nvgl_objects.cpp
// NVGLDriver - Buffers, Textures, Samplers, Programs, VAOs, FBOs, Queries, Fences
// Directly backed by NVGeForce.kext + Mesa NIL/NIR/NAK (zero Metal)
//

#include "nvgl/nvgl_internal.h"

#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <vector>

static inline uint8_t rd_u8(const void *p, size_t off) {
    return *((const uint8_t *)p + off);
}
static inline int8_t rd_i8(const void *p, size_t off) {
    return *((const int8_t *)p + off);
}
static inline uint16_t rd_u16(const void *p, size_t off) {
    uint16_t v = 0;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline uint32_t rd_u32(const void *p, size_t off) {
    uint32_t v = 0;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline uint64_t rd_u64(const void *p, size_t off) {
    uint64_t v = 0;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline void *rd_ptr(const void *p, size_t off) {
    void *v = nullptr;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline void wr_u8(void *p, size_t off, uint8_t v) {
    *((uint8_t *)p + off) = v;
}
static inline void wr_u32(void *p, size_t off, uint32_t v) {
    memcpy((uint8_t *)p + off, &v, sizeof(v));
}

// ============================================================================
// GL -> NVMTL Format Mapping Helpers
// ============================================================================

extern "C" uint64_t nvgl_gl_to_mtl_format(uint32_t gl_internal_fmt, uint32_t gl_fmt, uint32_t gl_type) {
    switch (gl_internal_fmt) {
        // 8-bit normalized / sRGB / integer
        case 0x803Cu: // GL_ALPHA8
            return 1u;  // A8Unorm
        case GL_R8:
        case GL_RED:
        case 0x8040u: // GL_LUMINANCE8
        case 0x804Bu: // GL_INTENSITY8
            return 10u; // R8Unorm
        case GL_R8_SNORM:
            return 12u;
        case GL_R8UI:
            return 13u;
        case GL_R8I:
            return 14u;
        case GL_RG8:
        case GL_RG:
        case 0x8045u: // GL_LUMINANCE8_ALPHA8
            return 30u; // RG8Unorm
        case GL_RG8_SNORM:
            return 32u;
        case GL_RG8UI:
            return 33u;
        case GL_RG8I:
            return 34u;
        case GL_RGBA8:
        case GL_RGBA:
        case GL_RGB8:
        case GL_RGB:
            if (gl_fmt == GL_BGRA) {
                return 80u; // BGRA8Unorm
            }
            return 70u; // RGBA8Unorm
        case GL_SRGB8_ALPHA8:
        case GL_SRGB8:
            return (gl_fmt == GL_BGRA) ? 81u : 71u;
        case GL_RGBA8_SNORM:
            return 72u;
        case GL_RGBA8UI:
        case GL_RGB8UI:
            return 73u;
        case GL_RGBA8I:
        case GL_RGB8I:
            return 74u;
        // 16-bit / 32-bit float & int
        case GL_R16:
        case 0x803Eu: // GL_ALPHA16
        case 0x8042u: // GL_LUMINANCE16
        case 0x804Du: // GL_INTENSITY16
            return 20u;
        case GL_R16_SNORM:
            return 22u;
        case GL_R16UI:
            return 23u;
        case GL_R16I:
            return 24u;
        case GL_R16F:
            return 25u;
        case GL_R32UI:
            return 53u;
        case GL_R32I:
            return 54u;
        case GL_R32F:
            return 55u;
        case GL_RG16:
        case 0x8048u: // GL_LUMINANCE16_ALPHA16
            return 60u;
        case GL_RG16_SNORM:
            return 62u;
        case GL_RG16UI:
            return 63u;
        case GL_RG16I:
            return 64u;
        case GL_RG16F:
            return 65u;
        case GL_RG32UI:
            return 103u;
        case GL_RG32I:
            return 104u;
        case GL_RG32F:
            return 105u;
        case GL_RGBA16:
        case GL_RGB16:
            return 110u;
        case GL_RGBA16_SNORM:
            return 112u;
        case GL_RGBA16UI:
        case GL_RGB16UI:
            return 113u;
        case GL_RGBA16I:
        case GL_RGB16I:
            return 114u;
        case GL_RGBA16F:
        case GL_RGB16F:
            return 115u;
        case GL_RGBA32UI:
        case GL_RGB32UI:
            return 123u;
        case GL_RGBA32I:
        case GL_RGB32I:
            return 124u;
        case GL_RGBA32F:
        case GL_RGB32F:
            return 125u;
        case GL_RGB10_A2:
            return 90u;
        case GL_R11F_G11F_B10F:
            return 92u;
        // Depth / Stencil
        case GL_DEPTH_COMPONENT16:
            return 250u; // Depth16Unorm
        case GL_DEPTH_COMPONENT24:
        case 0x81A7u: // GL_DEPTH_COMPONENT32
        case GL_DEPTH_COMPONENT:
            return 255u; // Depth24Unorm_Stencil8
        case GL_DEPTH_COMPONENT32F:
            return 252u; // Depth32Float
        case GL_DEPTH24_STENCIL8:
        case GL_DEPTH_STENCIL:
            return 255u; // Depth24Unorm_Stencil8
        case GL_DEPTH32F_STENCIL8:
            return 260u; // Depth32Float_Stencil8
        case 0x8D46u: // GL_STENCIL_INDEX1
        case 0x8D47u: // GL_STENCIL_INDEX4
        case GL_STENCIL_INDEX8:
        case 0x8D49u: // GL_STENCIL_INDEX16
        case GL_STENCIL_INDEX:
            return 253u; // Stencil8
        default:
            break;
    }
    if (gl_fmt == GL_DEPTH_STENCIL) {
        return 255u;
    }
    if (gl_fmt == GL_DEPTH_COMPONENT) {
        return (gl_type == GL_FLOAT) ? 252u : 255u;
    }
    if (gl_fmt == GL_BGRA) {
        return 80u;
    }
    return 70u; // RGBA8Unorm fallback
}

// ============================================================================
// OpenCL Image Format <-> NVMTL Pixel Format Mapping Helpers
// ============================================================================

static uint32_t cld_order_to_cl_order(uint32_t cld_order) {
    switch (cld_order) {
        case 1u:  return 0x10B0u; // CL_R
        case 2u:  return 0x10B1u; // CL_A
        case 3u:  return 0x10B2u; // CL_RG
        case 4u:  return 0x10B3u; // CL_RA
        case 5u:  return 0x10B4u; // CL_RGB
        case 6u:  return 0x10B5u; // CL_RGBA
        case 7u:  return 0x10B6u; // CL_BGRA
        case 8u:  return 0x10B7u; // CL_ARGB
        case 9u:  return 0x10B8u; // CL_INTENSITY
        case 10u: return 0x10B9u; // CL_LUMINANCE
        case 11u: return 0x10BAu; // CL_Rx
        case 12u: return 0x10BBu; // CL_RGx
        case 13u: return 0x10BCu; // CL_RGBx
        case 16u: return 0x10000006u; // CL_1RGB_APPLE
        case 17u: return 0x10000007u; // CL_BGR1_APPLE
        case 18u: return 0x10BEu; // CL_DEPTH_STENCIL
        case 19u: return 0x10BDu; // CL_DEPTH
        default:  return 0x10B5u; // CL_RGBA
    }
}

static uint32_t cld_type_to_cl_type(uint32_t cld_type) {
    switch (cld_type) {
        case 1u:  return 0x10D0u; // CL_SNORM_INT8
        case 2u:  return 0x10D1u; // CL_SNORM_INT16
        case 3u:  return 0x10D2u; // CL_UNORM_INT8
        case 4u:  return 0x10D3u; // CL_UNORM_INT16
        case 5u:  return 0x10D4u; // CL_UNORM_SHORT_565
        case 6u:  return 0x10D5u; // CL_UNORM_SHORT_555
        case 7u:  return 0x10D6u; // CL_UNORM_INT_101010
        case 8u:  return 0x10D7u; // CL_SIGNED_INT8
        case 9u:  return 0x10D8u; // CL_SIGNED_INT16
        case 10u: return 0x10D9u; // CL_SIGNED_INT32
        case 11u: return 0x10DAu; // CL_UNSIGNED_INT8
        case 12u: return 0x10DBu; // CL_UNSIGNED_INT16
        case 13u: return 0x10DCu; // CL_UNSIGNED_INT32
        case 14u: return 0x10DDu; // CL_HALF_FLOAT
        case 15u: return 0x10DEu; // CL_FLOAT
        case 17u: return 0x10DFu; // CL_UNORM_INT24
        default:  return 0x10D2u; // CL_UNORM_INT8
    }
}

extern "C" uint64_t nvgl_cl_image_format_to_mtl(uint32_t cld_order,
                                                uint32_t cld_type,
                                                uint32_t *out_cl_order,
                                                uint32_t *out_cl_type) {
    if (out_cl_order) {
        *out_cl_order = cld_order_to_cl_order(cld_order);
    }
    if (out_cl_type) {
        *out_cl_type = cld_type_to_cl_type(cld_type);
    }

    // Special depth / packed / swizzled orders first
    if (cld_order == 19u) { // CL_DEPTH
        if (cld_type == 4u)  return 250u; // Depth16Unorm
        if (cld_type == 15u) return 252u; // Depth32Float
        return 252u;
    }
    if (cld_order == 18u) { // CL_DEPTH_STENCIL
        return (cld_type == 15u) ? 260u : 255u;
    }
    if (cld_order == 7u || cld_order == 17u) { // CL_BGRA, CL_BGR1
        if (cld_type == 3u)  return 80u; // BGRA8Unorm
        if (cld_type == 11u) return 73u; // RGBA8Uint (swizzled)
        return 80u;
    }
    if (cld_order == 8u || cld_order == 16u) { // CL_ARGB, CL_1RGB
        if (cld_type == 3u)  return NVMTL_PIXEL_FORMAT_ARGB8_UNORM; // 84u
        if (cld_type == 11u) return 73u; // RGBA8Uint
        return NVMTL_PIXEL_FORMAT_ARGB8_UNORM;
    }
    if (cld_order == 5u && cld_type == 7u) { // CL_RGB + CL_UNORM_INT_101010
        return 90u; // RGB10A2Unorm
    }
    if (cld_order == 5u && cld_type == 5u) { // CL_RGB + CL_UNORM_SHORT_565
        return 40u; // B5G6R5Unorm
    }
    if (cld_order == 5u && cld_type == 6u) { // CL_RGB + CL_UNORM_SHORT_555
        return 41u; // A1BGR5Unorm
    }

    // Channel count grouping: 1-ch (R, A, INTENSITY, LUMINANCE, Rx), 2-ch (RG, RA, RGx), 4-ch (RGB, RGBA, RGBx)
    int channels = 4;
    switch (cld_order) {
        case 1u:  // CL_R
        case 2u:  // CL_A
        case 9u:  // CL_INTENSITY
        case 10u: // CL_LUMINANCE
        case 11u: // CL_Rx
            channels = 1;
            break;
        case 3u:  // CL_RG
        case 4u:  // CL_RA
        case 12u: // CL_RGx
            channels = 2;
            break;
        case 5u:  // CL_RGB
        case 6u:  // CL_RGBA
        case 13u: // CL_RGBx
        default:
            channels = 4;
            break;
    }

    if (channels == 1) {
        switch (cld_type) {
            case 1u:  return 12u; // R8Snorm
            case 2u:  return 22u; // R16Snorm
            case 3u:  return (cld_order == 2u) ? 1u : 10u; // A8Unorm / R8Unorm
            case 4u:  return 20u; // R16Unorm
            case 8u:  return 14u; // R8Sint
            case 9u:  return 24u; // R16Sint
            case 10u: return 54u; // R32Sint
            case 11u: return 13u; // R8Uint
            case 12u: return 23u; // R16Uint
            case 13u: return 53u; // R32Uint
            case 14u: return 25u; // R16Float
            case 15u: return 55u; // R32Float
            default:  return 10u;
        }
    }
    if (channels == 2) {
        switch (cld_type) {
            case 1u:  return 32u;  // RG8Snorm
            case 2u:  return 62u;  // RG16Snorm
            case 3u:  return 30u;  // RG8Unorm
            case 4u:  return 60u;  // RG16Unorm
            case 8u:  return 34u;  // RG8Sint
            case 9u:  return 64u;  // RG16Sint
            case 10u: return 104u; // RG32Sint
            case 11u: return 33u;  // RG8Uint
            case 12u: return 63u;  // RG16Uint
            case 13u: return 103u; // RG32Uint
            case 14u: return 65u;  // RG16Float
            case 15u: return 105u; // RG32Float
            default:  return 30u;
        }
    }
    switch (cld_type) {
        case 1u:  return 72u;  // RGBA8Snorm
        case 2u:  return 112u; // RGBA16Snorm
        case 3u:  return 70u;  // RGBA8Unorm
        case 4u:  return 110u; // RGBA16Unorm
        case 8u:  return 74u;  // RGBA8Sint
        case 9u:  return 114u; // RGBA16Sint
        case 10u: return 124u; // RGBA32Sint
        case 11u: return 73u;  // RGBA8Uint
        case 12u: return 113u; // RGBA16Uint
        case 13u: return 123u; // RGBA32Uint
        case 14u: return 115u; // RGBA16Float
        case 15u: return 125u; // RGBA32Float
        default:  return 70u;
    }
}

extern "C" void nvgl_mtl_format_to_cl_image_format(uint64_t mtl_fmt, uint32_t *out_order, uint32_t *out_type) {
    uint32_t order = 0x10B5u; // CL_RGBA
    uint32_t type = 0x10D2u;  // CL_UNORM_INT8
    switch (mtl_fmt) {
        case 1u:   order = 0x10B1u; type = 0x10D2u; break; // A8Unorm -> CL_A, CL_UNORM_INT8
        case 10u:
        case 11u:  order = 0x10B0u; type = 0x10D2u; break; // R8Unorm -> CL_R, CL_UNORM_INT8
        case 12u:  order = 0x10B0u; type = 0x10D0u; break; // R8Snorm -> CL_R, CL_SNORM_INT8
        case 13u:  order = 0x10B0u; type = 0x10DAu; break; // R8Uint -> CL_R, CL_UNSIGNED_INT8
        case 14u:  order = 0x10B0u; type = 0x10D7u; break; // R8Sint -> CL_R, CL_SIGNED_INT8
        case 20u:  order = 0x10B0u; type = 0x10D3u; break; // R16Unorm -> CL_R, CL_UNORM_INT16
        case 22u:  order = 0x10B0u; type = 0x10D1u; break; // R16Snorm -> CL_R, CL_SNORM_INT16
        case 23u:  order = 0x10B0u; type = 0x10DBu; break; // R16Uint -> CL_R, CL_UNSIGNED_INT16
        case 24u:  order = 0x10B0u; type = 0x10D8u; break; // R16Sint -> CL_R, CL_SIGNED_INT16
        case 25u:  order = 0x10B0u; type = 0x10DDu; break; // R16Float -> CL_R, CL_HALF_FLOAT
        case 30u:
        case 31u:  order = 0x10B2u; type = 0x10D2u; break; // RG8Unorm -> CL_RG, CL_UNORM_INT8
        case 32u:  order = 0x10B2u; type = 0x10D0u; break; // RG8Snorm -> CL_RG, CL_SNORM_INT8
        case 33u:  order = 0x10B2u; type = 0x10DAu; break; // RG8Uint -> CL_RG, CL_UNSIGNED_INT8
        case 34u:  order = 0x10B2u; type = 0x10D7u; break; // RG8Sint -> CL_RG, CL_SIGNED_INT8
        case 40u:  order = 0x10B4u; type = 0x10D4u; break; // B5G6R5Unorm -> CL_RGB, CL_UNORM_SHORT_565
        case 41u:  order = 0x10B4u; type = 0x10D5u; break; // A1BGR5Unorm -> CL_RGB, CL_UNORM_SHORT_555
        case 53u:  order = 0x10B0u; type = 0x10DCu; break; // R32Uint -> CL_R, CL_UNSIGNED_INT32
        case 54u:  order = 0x10B0u; type = 0x10D9u; break; // R32Sint -> CL_R, CL_SIGNED_INT32
        case 55u:  order = 0x10B0u; type = 0x10DEu; break; // R32Float -> CL_R, CL_FLOAT
        case 60u:  order = 0x10B2u; type = 0x10D3u; break; // RG16Unorm -> CL_RG, CL_UNORM_INT16
        case 62u:  order = 0x10B2u; type = 0x10D1u; break; // RG16Snorm -> CL_RG, CL_SNORM_INT16
        case 63u:  order = 0x10B2u; type = 0x10DBu; break; // RG16Uint -> CL_RG, CL_UNSIGNED_INT16
        case 64u:  order = 0x10B2u; type = 0x10D8u; break; // RG16Sint -> CL_RG, CL_SIGNED_INT16
        case 65u:  order = 0x10B2u; type = 0x10DDu; break; // RG16Float -> CL_RG, CL_HALF_FLOAT
        case 70u:
        case 71u:  order = 0x10B5u; type = 0x10D2u; break; // RGBA8Unorm -> CL_RGBA, CL_UNORM_INT8
        case 72u:  order = 0x10B5u; type = 0x10D0u; break; // RGBA8Snorm -> CL_RGBA, CL_SNORM_INT8
        case 73u:  order = 0x10B5u; type = 0x10DAu; break; // RGBA8Uint -> CL_RGBA, CL_UNSIGNED_INT8
        case 74u:  order = 0x10B5u; type = 0x10D7u; break; // RGBA8Sint -> CL_RGBA, CL_SIGNED_INT8
        case 80u:
        case 81u:  order = 0x10B6u; type = 0x10D2u; break; // BGRA8Unorm -> CL_BGRA, CL_UNORM_INT8
        case NVMTL_PIXEL_FORMAT_ARGB8_UNORM:
                   order = 0x10B7u; type = 0x10D2u; break; // ARGB8Unorm -> CL_ARGB, CL_UNORM_INT8
        case 90u:  order = 0x10B4u; type = 0x10D6u; break; // RGB10A2Unorm -> CL_RGB, CL_UNORM_INT_101010
        case 103u: order = 0x10B2u; type = 0x10DCu; break; // RG32Uint -> CL_RG, CL_UNSIGNED_INT32
        case 104u: order = 0x10B2u; type = 0x10D9u; break; // RG32Sint -> CL_RG, CL_SIGNED_INT32
        case 105u: order = 0x10B2u; type = 0x10DEu; break; // RG32Float -> CL_RG, CL_FLOAT
        case 110u: order = 0x10B5u; type = 0x10D3u; break; // RGBA16Unorm -> CL_RGBA, CL_UNORM_INT16
        case 112u: order = 0x10B5u; type = 0x10D1u; break; // RGBA16Snorm -> CL_RGBA, CL_SNORM_INT16
        case 113u: order = 0x10B5u; type = 0x10DBu; break; // RGBA16Uint -> CL_RGBA, CL_UNSIGNED_INT16
        case 114u: order = 0x10B5u; type = 0x10D8u; break; // RGBA16Sint -> CL_RGBA, CL_SIGNED_INT16
        case 115u: order = 0x10B5u; type = 0x10DDu; break; // RGBA16Float -> CL_RGBA, CL_HALF_FLOAT
        case 123u: order = 0x10B5u; type = 0x10DCu; break; // RGBA32Uint -> CL_RGBA, CL_UNSIGNED_INT32
        case 124u: order = 0x10B5u; type = 0x10D9u; break; // RGBA32Sint -> CL_RGBA, CL_SIGNED_INT32
        case 125u: order = 0x10B5u; type = 0x10DEu; break; // RGBA32Float -> CL_RGBA, CL_FLOAT
        case 250u: order = 0x10BDu; type = 0x10D3u; break; // Depth16Unorm -> CL_DEPTH, CL_UNORM_INT16
        case 252u: order = 0x10BDu; type = 0x10DEu; break; // Depth32Float -> CL_DEPTH, CL_FLOAT
        case 255u: order = 0x10BEu; type = 0x10DFu; break; // Depth24Unorm_Stencil8 -> CL_DEPTH_STENCIL, CL_UNORM_INT24
        case 260u: order = 0x10BEu; type = 0x10DEu; break; // Depth32Float_Stencil8 -> CL_DEPTH_STENCIL, CL_FLOAT
        default:   break;
    }
    if (out_order) *out_order = order;
    if (out_type) *out_type = type;
}

extern "C" uint32_t nvgl_gl_type_bytes(uint16_t gl_type) {
    switch (gl_type) {
        case GL_BYTE:
        case GL_UNSIGNED_BYTE:
            return 1;
        case GL_SHORT:
        case GL_UNSIGNED_SHORT:
        case GL_HALF_FLOAT:
            return 2;
        case GL_INT:
        case GL_UNSIGNED_INT:
        case GL_FLOAT:
        case GL_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_2_10_10_10_REV:
            return 4;
        case GL_DOUBLE:
            return 8;
        default:
            return 4;
    }
}

extern "C" uint32_t nvgl_gl_vertex_to_mtl_format(uint16_t gl_type, int8_t size, uint8_t normalized, bool is_integer) {
    int n = (size < 1) ? 4 : (size > 4 ? 4 : size);
    // Bit 0x100 tells decode_mtl_vertex_format to emit USCALED/SSCALED (OpenGL glVertexAttribPointer with normalized=GL_FALSE)
    uint32_t scaled_bit = (!normalized && !is_integer) ? 0x100u : 0u;
    switch (gl_type) {
        case GL_FLOAT:
            // MTLVertexFormatFloat=28, Float2=29, Float3=30, Float4=31
            return (uint32_t)(27 + n);
        case GL_HALF_FLOAT:
            // Half=53, Half2=25, Half3=26, Half4=27
            if (n == 1) return 53u;
            return (uint32_t)(23 + n);
        case GL_UNSIGNED_BYTE:
            if (normalized) {
                // UCharNormalized=47, UChar2Normalized=7, UChar3Normalized=8, UChar4Normalized=9
                return (n == 1) ? 47u : (uint32_t)(5 + n);
            } else {
                // UChar=45, UChar2=1, UChar3=2, UChar4=3 (or USCALED when !is_integer)
                return ((n == 1) ? 45u : (uint32_t)(n - 1)) | scaled_bit;
            }
        case GL_BYTE:
            if (normalized) {
                // CharNormalized=48, Char2Normalized=10, Char3Normalized=11, Char4Normalized=12
                return (n == 1) ? 48u : (uint32_t)(8 + n);
            } else {
                // Char=46, Char2=4, Char3=5, Char4=6 (or SSCALED when !is_integer)
                return ((n == 1) ? 46u : (uint32_t)(2 + n)) | scaled_bit;
            }
        case GL_UNSIGNED_SHORT:
            if (normalized) {
                // UShortNormalized=51, UShort2Normalized=19, UShort3Normalized=20, UShort4Normalized=21
                return (n == 1) ? 51u : (uint32_t)(17 + n);
            } else {
                // UShort=49, UShort2=13, UShort3=14, UShort4=15 (or USCALED when !is_integer)
                return ((n == 1) ? 49u : (uint32_t)(11 + n)) | scaled_bit;
            }
        case GL_SHORT:
            if (normalized) {
                // ShortNormalized=52, Short2Normalized=22, Short3Normalized=23, Short4Normalized=24
                return (n == 1) ? 52u : (uint32_t)(20 + n);
            } else {
                // Short=50, Short2=16, Short3=17, Short4=18 (or SSCALED when !is_integer)
                return ((n == 1) ? 50u : (uint32_t)(14 + n)) | scaled_bit;
            }
        case GL_INT:
            // Int=32, Int2=33, Int3=34, Int4=35 (or SSCALED when !is_integer)
            return (uint32_t)(31 + n) | scaled_bit;
        case GL_UNSIGNED_INT:
            // UInt=36, UInt2=37, UInt3=38, UInt4=39 (or USCALED when !is_integer)
            return (uint32_t)(35 + n) | scaled_bit;
        case GL_INT_2_10_10_10_REV:
            return 40u;
        case GL_UNSIGNED_INT_2_10_10_10_REV:
            return 41u;
        default:
            return 31u; // Float4
    }
}

// ============================================================================
// Buffers
// ============================================================================

// Rename/orphan a sysmem GPU buffer if it is currently referenced by an active GPU batch,
// avoiding synchronous GPU flushes on dynamic VBO/EBO/UBO streaming (Minecraft / PixiJS / WebGL2).
// When preserve_old is true, skips copying the [write_off, write_off + write_sz) range that will
// immediately be overwritten by the caller.
static void nvgl_buffer_prepare_cpu_write_range(NVGLBufferRec *buf,
                                                bool preserve_old,
                                                size_t write_off,
                                                size_t write_sz) {
    if (!buf || !buf->gpu_valid || !buf->sg || !buf->sg->dev) return;
    NVGLDeviceRec *dev = buf->sg->dev;
    NVGLBuffer old_buf = buf->gpu_buf;
    if (buf->dynamic_writes < 1000u) {
        buf->dynamic_writes++;
    }
    if (!nvgl_device_try_retire_resource(dev, old_buf)) {
        return; // Not referenced by any active batch (or flushed safely)
    }
    NVGLBuffer fresh = {};
    size_t alloc_bytes = buf->capacity ? buf->capacity : 256u;
    if (nvgl_device_pool_alloc(dev, alloc_bytes, &fresh)) {
        if (preserve_old && old_buf.cpu_ptr && fresh.cpu_ptr && buf->size > 0 && buf->size <= fresh.size) {
            if (write_sz == 0u || write_off >= buf->size) {
                memcpy(fresh.cpu_ptr, old_buf.cpu_ptr, buf->size);
            } else {
                if (write_off > 0u) {
                    memcpy(fresh.cpu_ptr, old_buf.cpu_ptr, write_off);
                }
                size_t write_end = write_off + write_sz;
                if (write_end < buf->size) {
                    memcpy((uint8_t *)fresh.cpu_ptr + write_end,
                           (const uint8_t *)old_buf.cpu_ptr + write_end,
                           buf->size - write_end);
                }
            }
        }
        buf->gpu_buf = fresh;
        buf->capacity = fresh.size;
    }
}

static void nvgl_buffer_prepare_cpu_write(NVGLBufferRec *buf, bool preserve_old) {
    nvgl_buffer_prepare_cpu_write_range(buf, preserve_old, 0u, 0u);
}

extern "C" void nvgl_buffer_ensure_loaded(NVGLBufferRec *buf) {
    if (!buf || !buf->gl_state) {
        return;
    }
    uint32_t dirty = buf->gl_plugin_data ? rd_u32(buf->gl_plugin_data, 0x00) : 0x5u;
    uint64_t data_size = rd_u64(buf->gl_state, 0x10);
    // Ultra-fast path for clean, already-loaded static VBO/EBO/UBO buffers (99%+ of draw calls)
    if (__builtin_expect(buf->gpu_valid && dirty == 0u && data_size == buf->size && data_size > 0u, 1)) {
        return;
    }
    if (!buf->sg || !buf->sg->dev) {
        return;
    }
    NVGLDeviceRec *dev = buf->sg->dev;
    void *src_data = rd_ptr(buf->gl_state, 0x00);
    uint64_t alloc_size = rd_u64(buf->gl_state, 0x08);
    size_t want_size = (size_t)(data_size ? data_size : alloc_size);
    if (want_size == 0) {
        if (buf->gl_plugin_data) {
            wr_u32(buf->gl_plugin_data, 0x00, 0u);
        }
        return;
    }

    bool need_alloc = !buf->gpu_valid || want_size > buf->capacity;
    if (need_alloc) {
        if (buf->gpu_valid) {
            if (!nvgl_device_try_retire_resource(dev, buf->gpu_buf)) {
                nvgl_device_pool_recycle(dev, buf->gpu_buf);
            }
            buf->gpu_valid = false;
            buf->capacity = 0;
        }
        size_t alloc_bytes = (want_size + 255u) & ~255ull;
        if (alloc_bytes < 256u) {
            alloc_bytes = 256u;
        }
        if (nvgl_device_pool_alloc(dev, alloc_bytes, &buf->gpu_buf)) {
            buf->gpu_valid = true;
            buf->capacity = buf->gpu_buf.size;
        }
    }

    buf->size = want_size;
    if (buf->gpu_valid && buf->gpu_buf.cpu_ptr && src_data && (need_alloc || (dirty & 4u) || dirty != 0)) {
        if (!need_alloc) {
            nvgl_buffer_prepare_cpu_write(buf, false);
        }
        if (buf->gpu_buf.cpu_ptr && want_size <= buf->capacity) {
            memcpy(buf->gpu_buf.cpu_ptr, src_data, want_size);
            buf->gpu_written = false;
        }
    }

    if (buf->gl_plugin_data) {
        wr_u32(buf->gl_plugin_data, 0x00, 0u);
    }
}

extern "C" NVGL_EXPORT int gldCreateBuffer(void *sg_raw, void **out_buf, void *state, void *plugin_data) {
    if (!sg_raw || !out_buf) {
        return NVGL_CGL_BAD_VALUE;
    }
    NVGLBufferRec *buf = (NVGLBufferRec *)calloc(1, sizeof(NVGLBufferRec));
    if (!buf) {
        return NVGL_CGL_BAD_ALLOC;
    }
    buf->sg = (NVGLShareGroupRec *)sg_raw;
    buf->gl_state = state;
    buf->gl_plugin_data = plugin_data;
    *out_buf = buf;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldLoadBuffer(void *ctx_raw, void *buf_raw) {
    (void)ctx_raw;
    NVGLBufferRec *buf = (NVGLBufferRec *)buf_raw;
    if (!buf) {
        return 0;
    }
    // OpenCL temporary host-backed transfer buffers (gl_state+0x1F != 0) carry the raw CPU host_ptr;
    // avoid allocating a redundant GPU staging buffer when gldCopyBufferDataWithQueue reads/writes host_ptr directly.
    if (buf->gl_state && rd_ptr(buf->gl_state, 0x00) != nullptr && rd_u8(buf->gl_state, 0x1F) != 0u) {
        return 1;
    }
    nvgl_buffer_ensure_loaded(buf);
    return 1;
}

extern "C" NVGL_EXPORT int gldBufferSubData(void *ctx_raw,
                                            void *buf_raw,
                                            intptr_t offset,
                                            intptr_t size,
                                            const void *data) {
    NVGLBufferRec *buf = (NVGLBufferRec *)buf_raw;
    if (!buf || size <= 0 || offset < 0) {
        return NVGL_CGL_NO_ERROR;
    }
    nvgl_buffer_ensure_loaded(buf);
    if (buf->gpu_valid && data && (size_t)(offset + size) <= buf->capacity) {
        bool preserve = !(offset == 0 && (size_t)size >= buf->size);
        bool used_dma = false;
        // For small partial updates into a large in-use buffer (> 2 MB or < 25% of a > 64 KB buffer,
        // e.g. Sodium 16-64MB chunk region VBOs), stage ONLY the delta bytes via hardware Copy Engine DMA!
        // Full overwrites and large partial updates (>= 25% of <= 2 MB dynamic VBOs, e.g. PixiJS/WebGL2)
        // use O(1) sysmem pool renaming with ZERO 3D WFI barrier and ZERO Copy Engine PCIe round-trip.
        const bool prefer_ce_dma =
            buf->gpu_buf.is_vram ||
            (preserve && (buf->gpu_written || buf->size > 2u * 1024u * 1024u ||
                          (buf->size > 65536u && (size_t)size * 4u < buf->size)) &&
             buf->sg && buf->sg->dev && nvgl_device_resource_is_busy(buf->sg->dev, buf->gpu_buf.resource_id));
        if (prefer_ce_dma) {
            used_dma = nvgl_batch_upload_buffer_subdata((NVGLContextRec *)ctx_raw,
                                                        buf,
                                                        (size_t)offset,
                                                        data,
                                                        (size_t)size);
        }
        if (!used_dma && buf->gpu_buf.cpu_ptr) {
            nvgl_buffer_prepare_cpu_write_range(buf, preserve, (size_t)offset, (size_t)size);
            if (buf->gpu_buf.cpu_ptr && (size_t)(offset + size) <= buf->capacity) {
                memcpy((uint8_t *)buf->gpu_buf.cpu_ptr + offset, data, (size_t)size);
                if (!preserve) buf->gpu_written = false;
            }
        }
    }
    if (buf->gl_state) {
        void *shadow = rd_ptr(buf->gl_state, 0x00);
        uint64_t shadow_sz = rd_u64(buf->gl_state, 0x10);
        if (shadow && data && (uint64_t)(offset + size) <= shadow_sz &&
            data != (const uint8_t *)shadow + offset) {
            memcpy((uint8_t *)shadow + offset, data, (size_t)size);
        }
    }
    return 1;
}

extern "C" NVGL_EXPORT int gldCopyBufferSubData(void *ctx_raw,
                                                void *src_raw,
                                                void *dst_raw,
                                                intptr_t src_off,
                                                intptr_t dst_off,
                                                intptr_t size) {
    NVGLBufferRec *src = (NVGLBufferRec *)src_raw;
    NVGLBufferRec *dst = (NVGLBufferRec *)dst_raw;
    if (!src || !dst || size <= 0 || src_off < 0 || dst_off < 0) {
        return NVGL_CGL_NO_ERROR;
    }
    nvgl_buffer_ensure_loaded(src);
    nvgl_buffer_ensure_loaded(dst);
    if (src->gpu_valid && dst->gpu_valid &&
        (size_t)(src_off + size) <= src->capacity && (size_t)(dst_off + size) <= dst->capacity) {
        // Always prefer pipelined GPU-to-GPU Copy Engine DMA: zero CPU copy, zero kernel realloc, zero GPU stall!
        // CRITICAL: Apple GLEngine glCopyBufferSubData_Core checks return != 0 for HW-handled; returning 0 triggers
        // gleSynchronizeBufferOnCurrentDevicesForRead -> gldRestoreBufferData (full sync GPU stall + shadow copy)!
        if (nvgl_batch_copy_buffer_subdata((NVGLContextRec *)ctx_raw,
                                           src,
                                           dst,
                                           (size_t)src_off,
                                           (size_t)dst_off,
                                           (size_t)size)) {
            return 1;
        }
        if (src->gpu_buf.cpu_ptr && dst->gpu_buf.cpu_ptr) {
            if (src->gpu_written && src->sg && src->sg->dev) {
                nvgl_device_flush_resource(src->sg->dev, src->gpu_buf.resource_id);
            }
            bool preserve = !(dst_off == 0 && (size_t)size >= dst->size);
            nvgl_buffer_prepare_cpu_write(dst, preserve);
            if (dst->gpu_buf.cpu_ptr && (size_t)(dst_off + size) <= dst->capacity) {
                memmove((uint8_t *)dst->gpu_buf.cpu_ptr + dst_off,
                        (const uint8_t *)src->gpu_buf.cpu_ptr + src_off,
                        (size_t)size);
            }
            if (dst->gl_state) {
                void *dsh = rd_ptr(dst->gl_state, 0x00);
                uint64_t dsz = rd_u64(dst->gl_state, 0x10);
                if (dsh && (uint64_t)(dst_off + size) <= dsz) {
                    memmove((uint8_t *)dsh + dst_off,
                            (const uint8_t *)dst->gpu_buf.cpu_ptr + dst_off,
                            (size_t)size);
                }
            }
            return 1;
        }
    }
    return 1;
}

extern "C" NVGL_EXPORT int gldRestoreBufferData(void *ctx_raw, void *buf_raw) {
    NVGLBufferRec *buf = (NVGLBufferRec *)buf_raw;
    if (!buf || !buf->gpu_valid || !buf->gl_state) {
        return NVGL_CGL_NO_ERROR;
    }
    if (!buf->gpu_written) {
        // CPU shadow in gl_state is already authoritative; avoid pointless GPU sync wait + full buffer memcpy!
        return NVGL_CGL_NO_ERROR;
    }
    void *shadow = rd_ptr(buf->gl_state, 0x00);
    uint64_t sz = rd_u64(buf->gl_state, 0x10);
    if (shadow && sz > 0 && sz <= buf->capacity) {
        if (buf->gpu_buf.is_vram || !buf->gpu_buf.cpu_ptr) {
            nvgl_download_vram_buffer((NVGLContextRec *)ctx_raw, buf, shadow, (size_t)sz);
        } else {
            if (buf->sg && buf->sg->dev) {
                nvgl_device_flush_resource(buf->sg->dev, buf->gpu_buf.resource_id);
            }
            memcpy(shadow, buf->gpu_buf.cpu_ptr, (size_t)sz);
        }
    }
    buf->gpu_written = false;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT void gldFinishBufferCPUAccess(void *ctx_raw, void *buf_raw, intptr_t off, intptr_t sz) {
    NVGLBufferRec *buf = (NVGLBufferRec *)buf_raw;
    if (!buf || !buf->gl_state) {
        return;
    }
    nvgl_buffer_ensure_loaded(buf);
    if (!buf->gpu_valid) {
        return;
    }
    void *shadow = rd_ptr(buf->gl_state, 0x00);
    uint64_t total = rd_u64(buf->gl_state, 0x10);
    if (!shadow) {
        return;
    }
    if (sz <= 0 || off < 0) {
        off = 0;
        sz = (intptr_t)total;
    }
    if ((size_t)(off + sz) <= buf->capacity && (uint64_t)(off + sz) <= total) {
        bool preserve = !(off == 0 && (size_t)sz >= buf->size);
        bool used_dma = false;
        const bool prefer_ce_dma =
            buf->gpu_buf.is_vram ||
            (preserve && (buf->gpu_written || buf->size > 2u * 1024u * 1024u ||
                          (buf->size > 65536u && (size_t)sz * 4u < buf->size)) &&
             buf->sg && buf->sg->dev && nvgl_device_resource_is_busy(buf->sg->dev, buf->gpu_buf.resource_id));
        if (prefer_ce_dma) {
            used_dma = nvgl_batch_upload_buffer_subdata((NVGLContextRec *)ctx_raw,
                                                        buf,
                                                        (size_t)off,
                                                        (const uint8_t *)shadow + off,
                                                        (size_t)sz);
        }
        if (!used_dma && buf->gpu_buf.cpu_ptr) {
            nvgl_buffer_prepare_cpu_write_range(buf, preserve, (size_t)off, (size_t)sz);
            if (buf->gpu_buf.cpu_ptr && (size_t)(off + sz) <= buf->capacity) {
                memcpy((uint8_t *)buf->gpu_buf.cpu_ptr + off, (const uint8_t *)shadow + off, (size_t)sz);
                if (!preserve) buf->gpu_written = false;
            }
        }
    }
}

extern "C" NVGL_EXPORT void gldReclaimBuffer(void *ctx_raw, void *buf_raw) {
    (void)ctx_raw;
    (void)buf_raw;
}

extern "C" NVGL_EXPORT void gldUnbindBuffer(void *ctx_raw, void *buf_raw) {
    (void)ctx_raw;
    (void)buf_raw;
}

extern "C" NVGL_EXPORT int gldDestroyBuffer(void *sg_raw, void *buf_raw) {
    (void)sg_raw;
    NVGLBufferRec *buf = (NVGLBufferRec *)buf_raw;
    if (!buf) {
        return NVGL_CGL_NO_ERROR;
    }
    if (buf->gpu_valid) {
        if (buf->sg && buf->sg->dev) {
            if (!nvgl_device_try_retire_resource(buf->sg->dev, buf->gpu_buf)) {
                nvgl_device_pool_recycle(buf->sg->dev, buf->gpu_buf);
            }
        } else {
            nvgl_buffer_free(&buf->gpu_buf);
        }
        buf->gpu_valid = false;
    }
    free(buf);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldGetBufferAllocationIdentifiers(void *buf_raw, uint32_t max_ids, uint32_t *ids) {
    NVGLBufferRec *buf = (NVGLBufferRec *)buf_raw;
    if (!buf || !buf->gpu_valid || !ids || max_ids == 0) {
        return 0;
    }
    ids[0] = buf->gpu_buf.resource_id;
    return 1;
}

// ============================================================================
// Textures
// ============================================================================

extern "C" void nvgl_texture_ensure_loaded(NVGLTextureRec *tex) {
    if (!tex || !tex->sg || !tex->sg->dev || !tex->gl_state) {
        return;
    }

    uint32_t flags_target = rd_u32(tex->gl_state, 0x00);
    uint16_t internal_fmt = rd_u16(tex->gl_state, 0x68);
    uint16_t w = rd_u16(tex->gl_state, 0x6a);
    uint16_t h = rd_u16(tex->gl_state, 0x6c);
    uint16_t d = rd_u16(tex->gl_state, 0x6e);
    uint16_t fmt = rd_u16(tex->gl_state, 0x70);
    uint16_t type = rd_u16(tex->gl_state, 0x72);
    // Ultra-fast O(1) path for clean, already-loaded regular textures (99.9% of draw calls)
    uint8_t tex_dirty = tex->gl_plugin_data ? rd_u8(tex->gl_plugin_data, 0x14) : 1u;
    uint8_t cur_mips = rd_u8(tex->gl_state, 0x79);
    if (cur_mips == 0) cur_mips = 1u;
    if (__builtin_expect(tex->gpu_valid && tex_dirty == 0u && !tex->is_iosurface &&
                         (flags_target & 0xc00u) == 0u && rd_ptr(tex->gl_state, 0xa8) == nullptr &&
                         (flags_target & 0xfu) == tex->target_kind &&
                         tex->target_kind != 7u && w == tex->width && h == tex->height &&
                         (d ? d : 1u) == tex->depth && cur_mips == tex->mip_levels &&
                         internal_fmt == tex->gl_internal_format && fmt == tex->gl_format && type == tex->gl_type, 1)) {
        return;
    }

    // GL_TEXTURE_BUFFER (target_kind == 7): backed directly by attached NVGLBufferRec* at gl_plugin_data + 0x00
    if ((flags_target & 0xfu) == 7u) {
        tex->target_kind = 7u;
        tex->gl_internal_format = internal_fmt;
        tex->gl_format = fmt;
        tex->gl_type = type;
        tex->mtl_pixel_format = nvgl_gl_to_mtl_format(internal_fmt, fmt, type);
        nvgl_mtl_format_to_cl_image_format(tex->mtl_pixel_format, &tex->cl_channel_order, &tex->cl_channel_type);
        NVGLBufferRec *tbo = tex->gl_plugin_data ? (NVGLBufferRec *)rd_ptr(tex->gl_plugin_data, 0x00) : nullptr;
        if (tbo) {
            nvgl_buffer_ensure_loaded(tbo);
            tex->gpu_valid = tbo->gpu_valid;
        } else {
            tex->gpu_valid = false;
        }
        if (tex->gl_plugin_data) {
            wr_u8(tex->gl_plugin_data, 0x14, 0u);
        }
        return;
    }
    // Apple GLDTextureStateRec: +0x78 is first_level (usually 0), +0x79 is total allocated mip_levels!
    uint8_t mips = rd_u8(tex->gl_state, 0x79);
    uint8_t samples = rd_u8(tex->gl_state, 0x7c);
    uint16_t iosurf_plane = rd_u16(tex->gl_state, 0xa0);
    IOSurfaceRef iosurf = nullptr;
    bool is_surface_tex = (flags_target & 0x400u) != 0u;
    uint64_t forced_mtl_fmt = 0u;

    if (is_surface_tex) {
        // Apple GL_TEXTURE_RECTANGLE surface binding (e.g. AppKit -[NSIOAccelSurface frontBuffer]):
        // sid is stored at gl_state + 0x0c; bind the WindowServer drawable's current front IOSurface!
        uint32_t sid = rd_u32(tex->gl_state, 0x0c);
        NVGLDeviceRec *dev = tex->sg->dev;
        pthread_mutex_lock(&dev->drawable_lock);
        for (int i = 0; i < NVGL_MAX_REG_DRAWABLES; ++i) {
            if (dev->reg_drawables[i].in_use && dev->reg_drawables[i].sid == sid) {
                iosurf = dev->reg_drawables[i].front_iosurf;
                iosurf_plane = 0;
                if (dev->reg_drawables[i].width > 0) w = (uint16_t)dev->reg_drawables[i].width;
                if (dev->reg_drawables[i].height > 0) h = (uint16_t)dev->reg_drawables[i].height;
                forced_mtl_fmt = nvgl_gl_to_mtl_format(0x8058u,
                                                       dev->reg_drawables[i].gl_format,
                                                       dev->reg_drawables[i].gl_type);
                break;
            }
        }
        pthread_mutex_unlock(&dev->drawable_lock);
    } else if ((flags_target & 0x800u) != 0u || rd_ptr(tex->gl_state, 0xa8) != nullptr) {
        iosurf = (IOSurfaceRef)rd_ptr(tex->gl_state, 0xa8);
    }

    if (w == 0) w = 1;
    if (h == 0) h = 1;
    if (d == 0) d = 1;
    if (iosurf != nullptr) {
        mips = 1;
    } else {
        uint32_t max_dim = std::max<uint32_t>(w, std::max<uint32_t>(h, ((flags_target & 0xfu) == 1u) ? d : 1u));
        uint8_t max_mips = 1u;
        while ((max_dim >> max_mips) > 0u && max_mips < 16u) {
            max_mips++;
        }
        if (mips == 0) mips = 1;
        if (mips > max_mips) mips = max_mips;
    }
    if (samples == 0) samples = 1;

    uint64_t mtl_fmt = forced_mtl_fmt ? forced_mtl_fmt : nvgl_gl_to_mtl_format(internal_fmt, fmt, type);
    if (iosurf != nullptr && !forced_mtl_fmt) {
        OSType pfmt = IOSurfaceGetPixelFormat(iosurf);
        if (pfmt == 'BGRA') mtl_fmt = 80u;
        else if (pfmt == 'RGBA' || pfmt == 'ABGR') mtl_fmt = 70u;
        else if (pfmt == 'RGhA') mtl_fmt = 115u;
    }
    bool dims_changed = !tex->gpu_valid || tex->width != w || tex->height != h || tex->depth != d ||
                        tex->mtl_pixel_format != mtl_fmt || tex->mip_levels != mips ||
                        tex->iosurface != iosurf || tex->iosurface_plane != iosurf_plane;

    if (dims_changed) {
        if (tex->gpu_valid) {
            if (!tex->sg || !tex->sg->dev || !nvgl_device_try_retire_resource(tex->sg->dev, tex->gpu_buf)) {
                nvgl_buffer_free(&tex->gpu_buf);
            }
            memset(&tex->gpu_buf, 0, sizeof(tex->gpu_buf));
            tex->gpu_valid = false;
        }
        tex->target_kind = flags_target & 0xfu;
        tex->gl_internal_format = internal_fmt;
        tex->gl_format = fmt;
        tex->gl_type = type;
        tex->mtl_pixel_format = mtl_fmt;
        nvgl_mtl_format_to_cl_image_format(mtl_fmt, &tex->cl_channel_order, &tex->cl_channel_type);
        tex->width = w;
        tex->height = h;
        tex->depth = d;
        tex->mip_levels = mips;
        tex->samples = samples;
        tex->iosurface = iosurf;
        tex->iosurface_plane = iosurf_plane;

        NVMTLTextureDesc td = {};
        td.mtl_pixel_format = mtl_fmt;
        // Exact Apple GLDTextureStateRec target_kind (flags & 0xf, verified from AppleMetalOpenGLRenderer):
        // 0=CUBE, 1=3D, 2=RECT, 3=2D, 4=1D, 5=2D_ARRAY, 6=1D_ARRAY, 7=BUFFER, 8=2D_MS, 9=2D_MS_ARRAY, 10=CUBE_ARRAY
        if (tex->target_kind == 0u) {
            td.dim = NVMTL_TEX_DIM_2D;
            td.depth = 1;
            td.array_len = 6;
        } else if (tex->target_kind == 10u) {
            td.dim = NVMTL_TEX_DIM_2D;
            td.depth = 1;
            td.array_len = (d >= 6u) ? d : 6u;
        } else if (tex->target_kind == 5u || tex->target_kind == 6u || tex->target_kind == 9u) {
            td.dim = NVMTL_TEX_DIM_2D;
            td.depth = 1;
            td.array_len = (d > 0u) ? d : 1u;
        } else if (tex->target_kind == 1u) {
            td.dim = NVMTL_TEX_DIM_3D;
            td.depth = (d > 0u) ? d : 1u;
            td.array_len = 1;
        } else {
            // 2=2D, 3=RECT, 4=1D, 7=BUFFER, 8=2D_MS
            td.dim = NVMTL_TEX_DIM_2D;
            td.depth = 1;
            td.array_len = 1;
        }
        td.width = w;
        td.height = h;
        td.mip_levels = mips;
        td.sample_count = 1;
        if (iosurf != nullptr) {
            tex->is_iosurface = true;
            tex->gpu_valid = nvgl_buffer_from_iosurface(tex->sg->dev->ioaccel_dev, iosurf, iosurf_plane, &tex->gpu_buf);
            if (tex->gpu_valid && tex->gpu_buf.is_vram && tex->gpu_buf.is_block_linear) {
                td.linear = false;
                td.explicit_row_stride_bytes = 0;
                tex->is_linear = false;
            } else {
                td.linear = true;
                size_t planes = IOSurfaceGetPlaneCount(iosurf);
                td.explicit_row_stride_bytes =
                    (uint32_t)(planes ? IOSurfaceGetBytesPerRowOfPlane(iosurf, iosurf_plane)
                                      : IOSurfaceGetBytesPerRow(iosurf));
                tex->is_linear = true;
            }
            if (!nvmtl_texture_layout_init(&tex->sg->dev->hw_info, &td, &tex->layout)) {
                td.linear = false;
                td.explicit_row_stride_bytes = 0;
                tex->is_linear = false;
                nvmtl_texture_layout_init(&tex->sg->dev->hw_info, &td, &tex->layout);
            }
            NVGL_LOG("  tex=%p bound IOSurface id=%u (surf_tex=%d) %ux%u mtl=%llu vram=%d bl=%d va=0x%llx",
                     (void *)tex, (unsigned)IOSurfaceGetID(iosurf), is_surface_tex ? 1 : 0,
                     w, h, (unsigned long long)mtl_fmt,
                     tex->gpu_buf.is_vram ? 1 : 0, tex->gpu_buf.is_block_linear ? 1 : 0,
                     (unsigned long long)tex->gpu_buf.gpu_va);
        } else {
            tex->is_iosurface = false;
            tex->is_linear = false;
            td.linear = false;
            nvmtl_texture_layout_init(&tex->sg->dev->hw_info, &td, &tex->layout);
            size_t bytes = (size_t)tex->layout.size_bytes;
            if (bytes < 4096) bytes = 4096;
            uint32_t depth_flag = 0u;
            bool is_ds_vram = false;
            switch (mtl_fmt) {
                case 250u: depth_flag = NVGL_RES_FLAG_DEPTH_Z16; is_ds_vram = true; break;
                case 255u: depth_flag = NVGL_RES_FLAG_DEPTH_Z24S8; is_ds_vram = true; break;
                case 252u: depth_flag = 0u; is_ds_vram = true; break; // Depth32Float uses VRAM generic PTE kind
                case 260u: depth_flag = NVGL_RES_FLAG_DEPTH_Z32FS8; is_ds_vram = true; break;
                case 253u: depth_flag = NVGL_RES_FLAG_STENCIL_S8; is_ds_vram = true; break;
                default: break;
            }
            if (is_ds_vram) {
                tex->gpu_valid = nvgl_buffer_alloc_ex(tex->sg->dev->ioaccel_dev, bytes, true, false, depth_flag, &tex->gpu_buf);
            } else if (bytes >= 65536u) {
                // Allocate large textures (>= 64KB, e.g. 8192x4096 block atlas, UI/particle atlases, FBOs)
                // directly in GDDR6 VRAM (336 GB/s) and upload sub-images via hardware Copy Engine DMA!
                tex->gpu_valid = nvgl_buffer_alloc(tex->sg->dev->ioaccel_dev, bytes, true, false, &tex->gpu_buf);
                if (!tex->gpu_valid) {
                    tex->gpu_valid = nvgl_buffer_alloc(tex->sg->dev->ioaccel_dev, bytes, false, false, &tex->gpu_buf);
                    if (tex->gpu_valid && tex->gpu_buf.cpu_ptr) {
                        memset(tex->gpu_buf.cpu_ptr, 0, bytes);
                    }
                }
            } else {
                tex->gpu_valid = nvgl_buffer_alloc(tex->sg->dev->ioaccel_dev, bytes, false, false, &tex->gpu_buf);
                if (tex->gpu_valid && tex->gpu_buf.cpu_ptr) {
                    memset(tex->gpu_buf.cpu_ptr, 0, bytes);
                }
            }
        }
    }

    if (tex->gl_plugin_data) {
        wr_u8(tex->gl_plugin_data, 0x14, 0u);
    }
}

extern "C" NVGL_EXPORT int gldCreateTexture(void *sg_raw, void **out_tex, void *state, void *plugin_data) {
    if (!sg_raw || !out_tex) {
        return NVGL_CGL_BAD_VALUE;
    }
    NVGLTextureRec *tex = (NVGLTextureRec *)calloc(1, sizeof(NVGLTextureRec));
    if (!tex) {
        return NVGL_CGL_BAD_ALLOC;
    }
    tex->sg = (NVGLShareGroupRec *)sg_raw;
    tex->gl_state = state;
    tex->gl_plugin_data = plugin_data;
    *out_tex = tex;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldLoadTexture(void *ctx_raw, void *tex_raw) {
    (void)ctx_raw;
    NVGLTextureRec *tex = (NVGLTextureRec *)tex_raw;
    if (!tex) {
        return 0;
    }
    nvgl_texture_ensure_loaded(tex);
    if (tex && tex->gl_state) {
        NVGL_LOG("gldLoadTexture(tex=%p %ux%ux%u fmt=0x%x/0x%x/0x%x mtl=%llu dirty=0x%x)",
                 tex_raw, tex->width, tex->height, tex->depth,
                 tex->gl_internal_format, tex->gl_format, tex->gl_type,
                 (unsigned long long)tex->mtl_pixel_format,
                 tex->gl_plugin_data ? rd_u8(tex->gl_plugin_data, 0x14) : 0);
    }
    return 1;
}

extern "C" NVGL_EXPORT int gldModifyTexture(void *ctx_raw, void *tex_raw, uint32_t flags) {
    (void)ctx_raw;
    NVGL_LOG("gldModifyTexture(tex=%p flags=0x%x)", tex_raw, flags);
    nvgl_texture_ensure_loaded((NVGLTextureRec *)tex_raw);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldModifyTexSubImage(void *ctx_raw,
                                                void *tex_raw,
                                                int32_t face,
                                                uint32_t level,
                                                int32_t x,
                                                int32_t y,
                                                int32_t z,
                                                int32_t w,
                                                int32_t h,
                                                int32_t d,
                                                uint32_t gl_fmt,
                                                uint32_t gl_type,
                                                const void *pixels,
                                                int32_t is_pbo,
                                                void *pbo_raw) {
    (void)ctx_raw;
    (void)gl_fmt;
    (void)gl_type;
    NVGLTextureRec *tex = (NVGLTextureRec *)tex_raw;
    uint32_t slice = (face > 0) ? (uint32_t)face : 0u;
    NVGL_LOG("gldModifyTexSubImage(tex=%p face=%d lvl=%u %d,%d,%d %dx%dx%d fmt=0x%x type=0x%x px=%p is_pbo=%d pbo=%p)",
             tex_raw, face, level, x, y, z, w, h, d, gl_fmt, gl_type, pixels, is_pbo, pbo_raw);
    if (!tex || w <= 0 || h <= 0) {
        return NVGL_CGL_NO_ERROR;
    }
    if (d <= 0) d = 1;
    nvgl_texture_ensure_loaded(tex);
    if (!tex->gpu_valid) {
        return NVGL_CGL_NO_ERROR;
    }
    tex->has_cpu_upload = true;
    // Use pipelined GPU Copy Engine DMA for VRAM textures AND for in-use sysmem textures
    // (e.g. Minecraft's 16x16 lightmap updated every frame) to avoid synchronous GPU pipeline stalls!
    bool use_gpu_dma = tex->gpu_buf.is_vram ||
                       (!tex->is_iosurface && !tex->layout.is_linear && tex->sg && tex->sg->dev &&
                        nvgl_device_resource_is_busy(tex->sg->dev, tex->gpu_buf.resource_id));
    if (!use_gpu_dma && !tex->gpu_buf.is_vram) {
        if (!tex->gpu_buf.cpu_ptr) {
            return NVGL_CGL_NO_ERROR;
        }
        if (tex->sg && tex->sg->dev) {
            nvgl_device_flush_resource(tex->sg->dev, tex->gpu_buf.resource_id);
        }
    }

    const void *src = pixels;
    if (pbo_raw) {
        NVGLBufferRec *pbo = (NVGLBufferRec *)pbo_raw;
        nvgl_buffer_ensure_loaded(pbo);
        const uint8_t *pbo_base = (pbo->gpu_valid && pbo->gpu_buf.cpu_ptr)
                                      ? (const uint8_t *)pbo->gpu_buf.cpu_ptr
                                      : (pbo->gl_state ? (const uint8_t *)rd_ptr(pbo->gl_state, 0x00) : nullptr);
        if (pbo_base) {
            uintptr_t off = (uintptr_t)pixels;
            if (pbo->gl_state) {
                uintptr_t sbase = (uintptr_t)rd_ptr(pbo->gl_state, 0x00);
                if (sbase != 0 && off >= sbase && off < sbase + pbo->capacity) {
                    off -= sbase;
                }
            }
            if (off < pbo->capacity) {
                src = pbo_base + off;
            }
        }
    }
    if (!src) {
        return NVGL_CGL_NO_ERROR;
    }

    NVMTLFormatInfo fi = {};
    if (!nvmtl_format_lookup(tex->mtl_pixel_format, &fi)) {
        return NVGL_CGL_NO_ERROR;
    }

    // Read GL_UNPACK_* parameters from GLDStateRec + 0x4eec (GLDPixelPackRec)
    int32_t unpack_row_len = 0;
    int32_t unpack_img_h = 0;
    int32_t unpack_skip_rows = 0;
    int32_t unpack_skip_pixels = 0;
    int32_t unpack_skip_images = 0;
    int32_t unpack_align = 4;
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (ctx && ctx->gl_state) {
        const uint8_t *up = (const uint8_t *)ctx->gl_state + 0x4eec;
        memcpy(&unpack_row_len, up + 0x00, 4);
        memcpy(&unpack_img_h, up + 0x08, 4);
        memcpy(&unpack_skip_rows, up + 0x10, 4);
        memcpy(&unpack_skip_pixels, up + 0x14, 4);
        memcpy(&unpack_skip_images, up + 0x18, 4);
        memcpy(&unpack_align, up + 0x1c, 4);
        NVGL_LOG("  unpack: row_len=%d img_h=%d skip_r=%d skip_p=%d skip_i=%d align=%d",
                 unpack_row_len, unpack_img_h, unpack_skip_rows, unpack_skip_pixels, unpack_skip_images, unpack_align);
        if (unpack_align != 1 && unpack_align != 2 && unpack_align != 4 && unpack_align != 8) {
            unpack_align = 4;
        }
        // Guard against any non-sensible values
        if (unpack_row_len < 0 || unpack_row_len > 65536) unpack_row_len = 0;
        if (unpack_img_h < 0 || unpack_img_h > 65536) unpack_img_h = 0;
        if (unpack_skip_rows < 0 || unpack_skip_rows > 65536) unpack_skip_rows = 0;
        if (unpack_skip_pixels < 0 || unpack_skip_pixels > 65536) unpack_skip_pixels = 0;
        if (unpack_skip_images < 0 || unpack_skip_images > 65536) unpack_skip_images = 0;
    }

    uint32_t src_comps = 4u;
    switch (gl_fmt) {
        case GL_RED:
        case 0x8D94u: // GL_RED_INTEGER
        case GL_ALPHA:
        case 0x1909u: // GL_LUMINANCE
        case GL_DEPTH_COMPONENT:
        case GL_STENCIL_INDEX:
            src_comps = 1u;
            break;
        case GL_RG:
        case 0x8228u: // GL_RG_INTEGER
        case 0x190Au: // GL_LUMINANCE_ALPHA
            src_comps = 2u;
            break;
        case GL_RGB:
        case GL_BGR:
        case 0x8D98u: // GL_RGB_INTEGER
        case 0x8D9Au: // GL_BGR_INTEGER
            src_comps = 3u;
            break;
        default:
            src_comps = 4u;
            break;
    }
    uint32_t src_elem_bytes = nvgl_gl_type_bytes((uint16_t)gl_type);
    if (gl_type == 0x8367u || gl_type == 0x8035u || gl_type == 0x84FAu) {
        // Packed 32-bit formats: GL_UNSIGNED_INT_8_8_8_8_REV, GL_UNSIGNED_INT_8_8_8_8, GL_UNSIGNED_INT_24_8
        src_comps = 1u;
        src_elem_bytes = 4u;
    }
    size_t src_pixel_bytes = (size_t)src_comps * src_elem_bytes;
    int32_t eff_row_pixels = (unpack_row_len > 0) ? unpack_row_len : w;
    size_t src_row_bytes = (size_t)eff_row_pixels * src_pixel_bytes;
    src_row_bytes = (src_row_bytes + (size_t)(unpack_align - 1)) & ~((size_t)(unpack_align - 1));
    int32_t eff_img_h = (unpack_img_h > 0) ? unpack_img_h : h;
    size_t src_img_bytes = src_row_bytes * (size_t)eff_img_h;

    const uint8_t *src_bytes = (const uint8_t *)src +
                               (size_t)std::max(0, unpack_skip_images) * src_img_bytes +
                               (size_t)std::max(0, unpack_skip_rows) * src_row_bytes +
                               (size_t)std::max(0, unpack_skip_pixels) * src_pixel_bytes;

    bool dst_is_rgba8 = (tex->mtl_pixel_format == 70u || tex->mtl_pixel_format == 71u);
    bool dst_is_bgra8 = (tex->mtl_pixel_format == 80u || tex->mtl_pixel_format == 81u);
    bool need_expand = (gl_type == GL_UNSIGNED_BYTE || gl_type == 0x8367u) &&
                       (dst_is_rgba8 || dst_is_bgra8) &&
                       ((src_pixel_bytes != 4u) ||
                        (dst_is_rgba8 && (gl_fmt == GL_BGRA || gl_fmt == GL_BGR)) ||
                        (dst_is_bgra8 && (gl_fmt == GL_RGBA || gl_fmt == GL_RGB)) ||
                        (gl_fmt == GL_RED || gl_fmt == GL_RG || gl_fmt == GL_ALPHA || gl_fmt == 0x1909u || gl_fmt == 0x190Au));

    if (need_expand) {
        size_t dst_row_bytes = (size_t)w * 4u;
        size_t dst_img_bytes = dst_row_bytes * (size_t)h;
        std::vector<uint8_t> conv(dst_img_bytes * (size_t)d);
        for (int32_t sz = 0; sz < d; ++sz) {
            for (int32_t sy = 0; sy < h; ++sy) {
                const uint8_t *sr = src_bytes + (size_t)sz * src_img_bytes + (size_t)sy * src_row_bytes;
                uint8_t *dr = conv.data() + (size_t)sz * dst_img_bytes + (size_t)sy * dst_row_bytes;
                for (int32_t sx = 0; sx < w; ++sx) {
                    const uint8_t *sp = sr + (size_t)sx * src_pixel_bytes;
                    uint8_t r = 0, g = 0, b = 0, a = 255;
                    if (gl_fmt == GL_RGB) {
                        r = sp[0]; g = sp[1]; b = sp[2]; a = 255;
                    } else if (gl_fmt == GL_BGR) {
                        b = sp[0]; g = sp[1]; r = sp[2]; a = 255;
                    } else if (gl_fmt == GL_BGRA) {
                        b = sp[0]; g = sp[1]; r = sp[2]; a = sp[3];
                    } else if (gl_fmt == GL_RGBA) {
                        r = sp[0]; g = sp[1]; b = sp[2]; a = sp[3];
                    } else if (gl_fmt == GL_RED) {
                        r = sp[0]; g = 0; b = 0; a = 255;
                    } else if (gl_fmt == GL_RG) {
                        r = sp[0]; g = sp[1]; b = 0; a = 255;
                    } else if (gl_fmt == GL_ALPHA) {
                        r = 0; g = 0; b = 0; a = sp[0];
                    } else if (gl_fmt == 0x1909u) { // GL_LUMINANCE
                        r = g = b = sp[0]; a = 255;
                    } else if (gl_fmt == 0x190Au) { // GL_LUMINANCE_ALPHA
                        r = g = b = sp[0]; a = sp[1];
                    } else {
                        r = sp[0]; g = sp[1]; b = sp[2]; a = sp[3];
                    }
                    uint8_t *dp = dr + (size_t)sx * 4u;
                    if (dst_is_bgra8) {
                        dp[0] = b; dp[1] = g; dp[2] = r; dp[3] = a;
                    } else {
                        dp[0] = r; dp[1] = g; dp[2] = b; dp[3] = a;
                    }
                }
            }
        }
        if (use_gpu_dma) {
            nvgl_batch_upload_vram_tex_subimage(ctx,
                                                tex,
                                                level,
                                                slice,
                                                (uint32_t)(x > 0 ? x : 0),
                                                (uint32_t)(y > 0 ? y : 0),
                                                (uint32_t)(z > 0 ? z : 0),
                                                (uint32_t)w,
                                                (uint32_t)h,
                                                (uint32_t)d,
                                                4u,
                                                conv.data(),
                                                dst_row_bytes,
                                                dst_img_bytes);
        } else {
            bool is_array_tex = (tex->target_kind == 5u || tex->target_kind == 6u ||
                                 tex->target_kind == 9u || tex->target_kind == 10u);
            uint32_t uz = (uint32_t)(z > 0 ? z : 0);
            nvmtl_texture_cpu_upload(&tex->layout,
                                     tex->gpu_buf.cpu_ptr,
                                     level,
                                     is_array_tex ? (slice + uz) : slice,
                                     (uint32_t)(x > 0 ? x : 0),
                                     (uint32_t)(y > 0 ? y : 0),
                                     is_array_tex ? 0u : uz,
                                     (uint32_t)w,
                                     (uint32_t)h,
                                     (uint32_t)d,
                                     conv.data(),
                                     dst_row_bytes,
                                     dst_img_bytes);
        }
    } else {
        if (use_gpu_dma) {
            nvgl_batch_upload_vram_tex_subimage(ctx,
                                                tex,
                                                level,
                                                slice,
                                                (uint32_t)(x > 0 ? x : 0),
                                                (uint32_t)(y > 0 ? y : 0),
                                                (uint32_t)(z > 0 ? z : 0),
                                                (uint32_t)w,
                                                (uint32_t)h,
                                                (uint32_t)d,
                                                fi.block_bytes ? fi.block_bytes : 4u,
                                                src_bytes,
                                                src_row_bytes,
                                                src_img_bytes);
        } else {
            bool is_array_tex = (tex->target_kind == 5u || tex->target_kind == 6u ||
                                 tex->target_kind == 9u || tex->target_kind == 10u);
            uint32_t uz = (uint32_t)(z > 0 ? z : 0);
            nvmtl_texture_cpu_upload(&tex->layout,
                                     tex->gpu_buf.cpu_ptr,
                                     level,
                                     is_array_tex ? (slice + uz) : slice,
                                     (uint32_t)(x > 0 ? x : 0),
                                     (uint32_t)(y > 0 ? y : 0),
                                     is_array_tex ? 0u : uz,
                                     (uint32_t)w,
                                     (uint32_t)h,
                                     (uint32_t)d,
                                     src_bytes,
                                     src_row_bytes,
                                     src_img_bytes);
        }
    }
    return 1;
}

extern "C" NVGL_EXPORT int gldCopyTexSubImage(void *ctx_raw,
                                              void *tex_raw,
                                              uint32_t level,
                                              uint32_t slice,
                                              int32_t xoff,
                                              int32_t yoff,
                                              int32_t zoff,
                                              int32_t x,
                                              int32_t y,
                                              int32_t w,
                                              int32_t h) {
    (void)ctx_raw; (void)tex_raw; (void)level; (void)slice;
    (void)xoff; (void)yoff; (void)zoff; (void)x; (void)y; (void)w; (void)h;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldCopyTextureData(void *ctx_raw, void *dst_raw, void *src_raw) {
    (void)ctx_raw; (void)dst_raw; (void)src_raw;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldReadTextureData(void *ctx_raw,
                                              void *tex_raw,
                                              uint32_t level,
                                              uint32_t slice,
                                              uint32_t fmt,
                                              uint32_t type,
                                              void *pixels,
                                              void *pack_state,
                                              void *pbo_raw) {
    (void)fmt; (void)type; (void)pack_state;
    NVGLTextureRec *tex = (NVGLTextureRec *)tex_raw;
    if (!tex || !tex->gpu_valid) {
        return NVGL_CGL_NO_ERROR;
    }
    void *dst = pixels;
    if (pbo_raw) {
        NVGLBufferRec *pbo = (NVGLBufferRec *)pbo_raw;
        nvgl_buffer_ensure_loaded(pbo);
        if (pbo->gpu_valid && pbo->gpu_buf.cpu_ptr) {
            dst = (uint8_t *)pbo->gpu_buf.cpu_ptr + (uintptr_t)pixels;
        }
    }
    if (!dst) {
        return NVGL_CGL_NO_ERROR;
    }
    NVMTLFormatInfo fi = {};
    if (!nvmtl_format_lookup(tex->mtl_pixel_format, &fi)) {
        return NVGL_CGL_NO_ERROR;
    }
    uint32_t mw = std::max(1u, tex->width >> level);
    uint32_t mh = std::max(1u, tex->height >> level);
    uint32_t md = std::max(1u, tex->depth >> level);
    size_t row_bytes = (size_t)mw * fi.block_bytes;
    if (tex->gpu_buf.is_vram || !tex->gpu_buf.cpu_ptr) {
        nvgl_download_vram_tex_level((NVGLContextRec *)ctx_raw, tex, level, slice, dst, row_bytes, row_bytes * mh);
        return NVGL_CGL_NO_ERROR;
    }
    if (tex->sg && tex->sg->dev) {
        nvgl_device_flush_resource(tex->sg->dev, tex->gpu_buf.resource_id);
    }
    nvmtl_texture_cpu_download(&tex->layout,
                               tex->gpu_buf.cpu_ptr,
                               level,
                               slice,
                               0,
                               0,
                               0,
                               mw,
                               mh,
                               md,
                               dst,
                               row_bytes,
                               row_bytes * mh);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldRestoreTextureData(void *ctx_raw, void *tex_raw) {
    (void)ctx_raw; (void)tex_raw;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldGenerateTexMipmaps(void *ctx_raw, void *tex_raw, uint32_t flags) {
    (void)flags;
    NVGLTextureRec *tex = (NVGLTextureRec *)tex_raw;
    if (!tex) return NVGL_CGL_NO_ERROR;
    nvgl_texture_ensure_loaded(tex);
    if (!tex->gpu_valid || tex->mip_levels <= 1u) {
        return NVGL_CGL_NO_ERROR;
    }
    if (!tex->gpu_buf.is_vram && !tex->gpu_buf.cpu_ptr) {
        return NVGL_CGL_NO_ERROR;
    }
    if (!tex->gpu_buf.is_vram && tex->sg && tex->sg->dev) {
        nvgl_device_flush_resource(tex->sg->dev, tex->gpu_buf.resource_id);
    }

    NVMTLFormatInfo fi = {};
    if (!nvmtl_format_lookup(tex->mtl_pixel_format, &fi) || fi.is_compressed || fi.is_depth || fi.is_stencil) {
        return NVGL_CGL_NO_ERROR;
    }
    uint32_t bpp = fi.block_bytes;
    if (bpp != 1u && bpp != 2u && bpp != 4u) {
        return NVGL_CGL_NO_ERROR;
    }

    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    uint32_t slices = tex->layout.array_len ? tex->layout.array_len : 1u;
    for (uint32_t s = 0; s < slices; ++s) {
        uint32_t pw = tex->width;
        uint32_t ph = tex->height;
        std::vector<uint8_t> prev((size_t)pw * ph * bpp);
        if (tex->gpu_buf.is_vram) {
            if (!nvgl_download_vram_tex_level(ctx, tex, 0u, s, prev.data(), (size_t)pw * bpp, prev.size())) {
                return NVGL_CGL_NO_ERROR;
            }
        } else {
            nvmtl_texture_cpu_download(&tex->layout,
                                       tex->gpu_buf.cpu_ptr,
                                       0u,
                                       s,
                                       0u,
                                       0u,
                                       0u,
                                       pw,
                                       ph,
                                       1u,
                                       prev.data(),
                                       (size_t)pw * bpp,
                                       prev.size());
        }

        for (uint32_t lvl = 1u; lvl < tex->mip_levels; ++lvl) {
            uint32_t nw = std::max(1u, pw >> 1);
            uint32_t nh = std::max(1u, ph >> 1);
            std::vector<uint8_t> next((size_t)nw * nh * bpp);
            for (uint32_t y = 0; y < nh; ++y) {
                uint32_t y0 = std::min(y * 2u, ph - 1u);
                uint32_t y1 = std::min(y * 2u + 1u, ph - 1u);
                for (uint32_t x = 0; x < nw; ++x) {
                    uint32_t x0 = std::min(x * 2u, pw - 1u);
                    uint32_t x1 = std::min(x * 2u + 1u, pw - 1u);
                    const uint8_t *p00 = prev.data() + ((size_t)y0 * pw + x0) * bpp;
                    const uint8_t *p10 = prev.data() + ((size_t)y0 * pw + x1) * bpp;
                    const uint8_t *p01 = prev.data() + ((size_t)y1 * pw + x0) * bpp;
                    const uint8_t *p11 = prev.data() + ((size_t)y1 * pw + x1) * bpp;
                    uint8_t *dst = next.data() + ((size_t)y * nw + x) * bpp;
                    for (uint32_t c = 0; c < bpp; ++c) {
                        dst[c] = (uint8_t)(((uint32_t)p00[c] + p10[c] + p01[c] + p11[c] + 2u) >> 2);
                    }
                }
            }
            if (tex->gpu_buf.is_vram) {
                nvgl_batch_upload_vram_tex_subimage(ctx,
                                                    tex,
                                                    lvl,
                                                    s,
                                                    0u,
                                                    0u,
                                                    0u,
                                                    nw,
                                                    nh,
                                                    1u,
                                                    bpp,
                                                    next.data(),
                                                    (size_t)nw * bpp,
                                                    next.size());
            } else {
                nvmtl_texture_cpu_upload(&tex->layout,
                                         tex->gpu_buf.cpu_ptr,
                                         lvl,
                                         s,
                                         0u,
                                         0u,
                                         0u,
                                         nw,
                                         nh,
                                         1u,
                                         next.data(),
                                         (size_t)nw * bpp,
                                         next.size());
            }
            prev.swap(next);
            pw = nw;
            ph = nh;
        }
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldGetTextureLevelInfo(void *tex_raw, uint32_t level, uint32_t slice, void *info_out) {
    (void)tex_raw; (void)level; (void)slice; (void)info_out;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldIsTextureResident(void *ctx_raw, void *tex_raw) {
    (void)ctx_raw;
    NVGLTextureRec *tex = (NVGLTextureRec *)tex_raw;
    return (tex && tex->gpu_valid) ? 1 : 0;
}

extern "C" NVGL_EXPORT void gldUnbindTexture(void *ctx_raw, void *tex_raw) {
    (void)ctx_raw; (void)tex_raw;
}

extern "C" NVGL_EXPORT void gldReclaimTexture(void *ctx_raw, void *tex_raw) {
    (void)ctx_raw; (void)tex_raw;
}

extern "C" NVGL_EXPORT int gldDestroyTexture(void *sg_raw, void *tex_raw) {
    (void)sg_raw;
    NVGLTextureRec *tex = (NVGLTextureRec *)tex_raw;
    if (!tex) {
        return NVGL_CGL_NO_ERROR;
    }
    if (tex->gpu_valid) {
        if (tex->sg && tex->sg->dev) {
            if (!nvgl_device_try_retire_resource(tex->sg->dev, tex->gpu_buf)) {
                nvgl_buffer_free(&tex->gpu_buf);
            }
        } else {
            nvgl_buffer_free(&tex->gpu_buf);
        }
        tex->gpu_valid = false;
    }
    free(tex);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldGetTextureAllocationIdentifiers(void *tex_raw, uint32_t max_ids, uint32_t *ids) {
    NVGLTextureRec *tex = (NVGLTextureRec *)tex_raw;
    if (!tex || !tex->gpu_valid || !ids || max_ids == 0) {
        return 0;
    }
    ids[0] = tex->gpu_buf.resource_id;
    return 1;
}

// ============================================================================
// Samplers
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateSampler(void *sg_raw, void **out_samp, void *state, void *plugin_data) {
    if (!sg_raw || !out_samp) {
        return NVGL_CGL_BAD_VALUE;
    }
    NVGLSamplerRec *s = (NVGLSamplerRec *)calloc(1, sizeof(NVGLSamplerRec));
    if (!s) {
        return NVGL_CGL_BAD_ALLOC;
    }
    s->sg = (NVGLShareGroupRec *)sg_raw;
    s->gl_state = state;
    if (plugin_data) {
        wr_u8(plugin_data, 0x00, 0u);
    }
    *out_samp = s;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroySampler(void *sg_raw, void *samp_raw) {
    (void)sg_raw;
    free(samp_raw);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Pipeline Programs (PPStream -> Mesa NIR -> Mesa NAK -> Turing+ SASS + SPH)
// ============================================================================

static void pipeline_free_compiled(NVGLPipelineProgramRec *pp) {
    if (!pp) return;
    if (pp->code_buf_valid) {
        if (pp->sg && pp->sg->dev) {
            if (!nvgl_device_try_retire_resource(pp->sg->dev, pp->code_buf)) {
                nvgl_buffer_free(&pp->code_buf);
            }
        } else {
            nvgl_buffer_free(&pp->code_buf);
        }
        pp->code_buf_valid = false;
    }
    if (pp->compiled_shader) {
        nvpp_shader_result_destroy(pp->compiled_shader);
        pp->compiled_shader = nullptr;
    }
    pp->compiled = false;
    pp->compile_failed = false;
}

extern "C" bool nvgl_pipeline_ensure_compiled(NVGLPipelineProgramRec *pp, NVGLDeviceRec *dev, NVPPStage stage) {
    if (!pp || !dev || !dev->pp_compiler || !pp->gl_data) {
        return false;
    }
    if (pp->compiled && pp->code_buf_valid && pp->stage == stage) {
        return true;
    }
    if (pp->compile_failed && pp->stage == stage) {
        return false;
    }

    pipeline_free_compiled(pp);
    pp->stage = stage;

    // GLEngine stores Apple PPStreamToken* at gl_data+0x08 (sometimes +0x10)
    const uint32_t *ppstream = (const uint32_t *)rd_ptr(pp->gl_data, 0x08);
    if (!ppstream) {
        ppstream = (const uint32_t *)rd_ptr(pp->gl_data, 0x10);
    }
    if (!ppstream) {
        NVGL_LOG("pipeline %p stage %d: null PPStream pointer", (void *)pp, (int)stage);
        pp->compile_failed = true;
        return false;
    }

    uint32_t total_tokens = ppstream[6];
    if (total_tokens < 18u || total_tokens > 1000000u) {
        NVGL_LOG("pipeline %p stage %d: invalid PPStream token count %u (target=0x%x)",
                 (void *)pp, (int)stage, total_tokens, ppstream[0]);
        pp->compile_failed = true;
        return false;
    }

    if (getenv("NVGL_DUMP_PP")) {
        typedef char *(*DisFn)(const void *, int);
        DisFn dis = (DisFn)dlsym(RTLD_DEFAULT, "glpPPDisassemble");
        if (dis) {
            char *txt = dis(ppstream, 0);
            if (txt) {
                fprintf(stderr, "=== PPStream stage=%d tokens=%u ===\n%s\n", (int)stage, total_tokens, txt);
                free(txt);
            }
        }
        for (uint32_t t = 0; t < total_tokens && t < 330; ++t) {
            fprintf(stderr, "  tok[%3u] = 0x%08x 0x%08x\n", t, ppstream[t * 2], ppstream[t * 2 + 1]);
        }
        fflush(stderr);
    }

    NVPPShaderResult *res = nvpp_compile_ppstream(dev->pp_compiler,
                                                  ppstream,
                                                  (size_t)total_tokens * 2u,
                                                  getenv("NVGL_DUMP_NIR") != nullptr,
                                                  getenv("NVGL_DUMP_ASM") != nullptr);
    if (!res || !res->ok) {
        NVGL_LOG("PPStream compile FAILED pp=%p stage=%d target=0x%x toks=%u: %s",
                 (void *)pp, (int)stage, ppstream[0], total_tokens,
                 res ? res->error_msg : "(null result)");
        if (res) nvpp_shader_result_destroy(res);
        pp->compile_failed = true;
        return false;
    }

    // Upload 128-byte SPH + SASS code into GPU buffer with >= 4KB mapped zero guard padding
    // so NVIDIA Turing+ SM instruction prefetcher never faults past the end of the shader page.
    size_t hdr_size = 128;
    size_t code_size = res->code_size;
    size_t total_alloc = (hdr_size + code_size + 4096u + 4095u) & ~4095ull;

    if (!nvgl_buffer_alloc(dev->ioaccel_dev, total_alloc, false, false, &pp->code_buf)) {
        nvpp_shader_result_destroy(res);
        pp->compile_failed = true;
        return false;
    }

    memset(pp->code_buf.cpu_ptr, 0, total_alloc);
    memcpy(pp->code_buf.cpu_ptr, res->sph, sizeof(res->sph));
    if (res->code && code_size > 0) {
        memcpy((uint8_t *)pp->code_buf.cpu_ptr + hdr_size, res->code, code_size);
    }

    pp->compiled_shader = res;
    pp->compiled = true;
    pp->code_buf_valid = true;
    pp->sph_gpu_va = pp->code_buf.gpu_va;
    pp->rodata_gpu_va = 0;
    pp->num_gprs = res->num_gprs ? res->num_gprs : 32u;
    pp->total_code_size = (uint32_t)(hdr_size + code_size);
    pp->writes_depth = res->writes_depth;
    __atomic_fetch_add(&dev->gl_shader_gen, 1u, __ATOMIC_RELEASE);

    if (res->nir_str) fprintf(stderr, "=== NIR stage=%d ===\n%s\n", (int)stage, res->nir_str);
    if (res->asm_str) fprintf(stderr, "=== SASS stage=%d ===\n%s\n", (int)stage, res->asm_str);
    NVGL_LOG("Compiled PPStream pp=%p stage=%d -> %zuB SASS, %u GPRs, sph_va=0x%llx",
             (void *)pp,
             (int)stage,
             code_size,
             pp->num_gprs,
             (unsigned long long)pp->sph_gpu_va);
    return true;
}

extern "C" NVGL_EXPORT int gldCreatePipelineProgram(void *sg_raw, void **out_pp, void *data, uint32_t *dirty_ptr) {
    if (!sg_raw || !out_pp) {
        return NVGL_CGL_BAD_VALUE;
    }
    NVGLPipelineProgramRec *pp = (NVGLPipelineProgramRec *)calloc(1, sizeof(NVGLPipelineProgramRec));
    if (!pp) {
        return NVGL_CGL_BAD_ALLOC;
    }
    pp->sg = (NVGLShareGroupRec *)sg_raw;
    pp->gl_data = data;
    pp->dirty_ptr = dirty_ptr;
    *out_pp = pp;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldModifyPipelineProgram(void *ctx_raw, void *pp_raw, uint32_t flags) {
    (void)ctx_raw;
    (void)flags;
    NVGLPipelineProgramRec *pp = (NVGLPipelineProgramRec *)pp_raw;
    if (!pp) {
        return NVGL_CGL_NO_ERROR;
    }
    pipeline_free_compiled(pp);
    if (pp->dirty_ptr) {
        *pp->dirty_ptr = 0;
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldGetPipelineProgramInfo(void *ctx_raw, void *pp_raw, uint32_t pname, void *out) {
    (void)ctx_raw; (void)pp_raw; (void)pname;
    if (out) {
        *(uint32_t *)out = 0;
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT void gldUnbindPipelineProgram(void *ctx_raw, void *pp_raw) {
    (void)ctx_raw; (void)pp_raw;
}

extern "C" NVGL_EXPORT int gldDestroyPipelineProgram(void *sg_raw, void *pp_raw) {
    (void)sg_raw;
    NVGLPipelineProgramRec *pp = (NVGLPipelineProgramRec *)pp_raw;
    if (!pp) {
        return NVGL_CGL_NO_ERROR;
    }
    pipeline_free_compiled(pp);
    free(pp);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Programs
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateProgram(void *sg_raw, void **out_prog, void *state, void *pp_progs) {
    if (!sg_raw || !out_prog) {
        return NVGL_CGL_BAD_VALUE;
    }
    NVGLProgramRec *prog = (NVGLProgramRec *)calloc(1, sizeof(NVGLProgramRec));
    if (!prog) {
        return NVGL_CGL_BAD_ALLOC;
    }
    prog->sg = (NVGLShareGroupRec *)sg_raw;
    prog->gl_state = state;
    prog->gl_stages = (NVGLPipelineProgramRec **)pp_progs;
    *out_prog = prog;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyProgram(void *sg_raw, void *prog_raw) {
    (void)sg_raw;
    free(prog_raw);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Vertex Array Objects (VAO)
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateVertexArray(void *sg_raw, void **out_vao, void *state, void *buffers) {
    if (!sg_raw || !out_vao) {
        return NVGL_CGL_BAD_VALUE;
    }
    NVGLVertexArrayRec *vao = (NVGLVertexArrayRec *)calloc(1, sizeof(NVGLVertexArrayRec));
    if (!vao) {
        return NVGL_CGL_BAD_ALLOC;
    }
    vao->sg = (NVGLShareGroupRec *)sg_raw;
    vao->gl_state = state;
    vao->gl_buffers = buffers;
    *out_vao = vao;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldModifyVertexArray(void *ctx_raw, void *vao_raw) {
    (void)ctx_raw; (void)vao_raw;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT void gldFlushVertexArray(void *ctx_raw, void *vao_raw) {
    (void)ctx_raw; (void)vao_raw;
}

extern "C" NVGL_EXPORT void gldReclaimVertexArray(void *ctx_raw, void *vao_raw) {
    (void)ctx_raw; (void)vao_raw;
}

extern "C" NVGL_EXPORT void gldUnbindVertexArray(void *ctx_raw, void *vao_raw) {
    (void)ctx_raw; (void)vao_raw;
}

extern "C" NVGL_EXPORT int gldDestroyVertexArray(void *sg_raw, void *vao_raw) {
    (void)sg_raw;
    free(vao_raw);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Framebuffer Objects (FBO)
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateFramebuffer(void *sg_raw, void **out_fbo, void *state, void *attachments) {
    if (!sg_raw || !out_fbo) {
        return NVGL_CGL_BAD_VALUE;
    }
    NVGLFramebufferRec *fbo = (NVGLFramebufferRec *)calloc(1, sizeof(NVGLFramebufferRec));
    if (!fbo) {
        return NVGL_CGL_BAD_ALLOC;
    }
    fbo->sg = (NVGLShareGroupRec *)sg_raw;
    fbo->gl_state = state;
    fbo->gl_attachments = attachments;
    *out_fbo = fbo;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldLoadFramebuffer(void *ctx_raw, void *fbo_raw) {
    (void)ctx_raw;
    NVGLFramebufferRec *fbo = (NVGLFramebufferRec *)fbo_raw;
    if (!fbo || !fbo->gl_state || !fbo->gl_attachments) {
        return NVGL_CGL_NO_ERROR;
    }

    uint32_t att_mask = rd_u32(fbo->gl_state, 0xc0);
    uint32_t w = 0, h = 0;
    bool has_any = false;

    for (uint32_t i = 0; i < 8; ++i) {
        NVGLTextureRec *ctex = (NVGLTextureRec *)rd_ptr(fbo->gl_attachments, i * 8u);
        if (ctex && (att_mask & (1u << i))) {
            nvgl_texture_ensure_loaded(ctex);
            if (!has_any) {
                w = ctex->width;
                h = ctex->height;
                has_any = true;
            }
        }
    }
    NVGLTextureRec *dtex = (NVGLTextureRec *)rd_ptr(fbo->gl_attachments, 0x40);
    if (dtex && (att_mask & (1u << 8))) {
        nvgl_texture_ensure_loaded(dtex);
        if (!has_any) {
            w = dtex->width;
            h = dtex->height;
            has_any = true;
        }
    }
    NVGLTextureRec *stex = (NVGLTextureRec *)rd_ptr(fbo->gl_attachments, 0x48);
    if (stex && (att_mask & (1u << 9))) {
        nvgl_texture_ensure_loaded(stex);
        if (!has_any) {
            w = stex->width;
            h = stex->height;
            has_any = true;
        }
    }

    fbo->width = w;
    fbo->height = h;
    fbo->complete = has_any && w > 0 && h > 0;

    // Clear dirty (+0x50), set incomplete (+0x51): 0 = complete, 1 = incomplete
    wr_u8(fbo->gl_attachments, 0x50, 0u);
    wr_u8(fbo->gl_attachments, 0x51, fbo->complete ? 0u : 1u);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT void gldReclaimFramebuffer(void *ctx_raw, void *fbo_raw) {
    (void)ctx_raw; (void)fbo_raw;
}

extern "C" NVGL_EXPORT void gldUnbindFramebuffer(void *ctx_raw, void *fbo_raw) {
    (void)ctx_raw; (void)fbo_raw;
}

extern "C" NVGL_EXPORT void gldDiscardFramebuffer(void *ctx_raw, uint32_t mask) {
    (void)ctx_raw; (void)mask;
}

extern "C" NVGL_EXPORT int gldDestroyFramebuffer(void *sg_raw, void *fbo_raw) {
    (void)sg_raw;
    free(fbo_raw);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Queries, Fences, Object Sync & Memory Plugin Stubs
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateQuery(void *sg_raw, void **out_q, uint32_t type) {
    if (!sg_raw || !out_q) return NVGL_CGL_BAD_VALUE;
    NVGLQueryRec *q = (NVGLQueryRec *)calloc(1, sizeof(NVGLQueryRec));
    if (!q) return NVGL_CGL_BAD_ALLOC;
    q->sg = (NVGLShareGroupRec *)sg_raw;
    q->type = type;
    *out_q = q;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldModifyQuery(void *ctx_raw, void *q_raw, uint32_t op) {
    (void)ctx_raw;
    NVGLQueryRec *q = (NVGLQueryRec *)q_raw;
    if (q) {
        if (op == 1) {
            q->result = 1;
            q->ready = true;
        }
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldGetQueryInfo(void *ctx_raw, void *q_raw, uint32_t pname, void *out) {
    (void)ctx_raw;
    NVGLQueryRec *q = (NVGLQueryRec *)q_raw;
    if (out) {
        if (pname == 0x8867 /* GL_QUERY_RESULT_AVAILABLE */) {
            *(uint32_t *)out = 1;
        } else {
            *(uint64_t *)out = q ? q->result : 1;
        }
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyQuery(void *sg_raw, void *q_raw) {
    (void)sg_raw;
    free(q_raw);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldCreateFence(void *sg_raw, void **out_f) {
    if (!sg_raw || !out_f) return NVGL_CGL_BAD_VALUE;
    NVGLFenceRec *f = (NVGLFenceRec *)calloc(1, sizeof(NVGLFenceRec));
    if (!f) return NVGL_CGL_BAD_ALLOC;
    f->sg = (NVGLShareGroupRec *)sg_raw;
    f->signaled = true;
    f->status = 3u; // COMPLETE until attached to a queue
    *out_f = f;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldClearFence(void *sg_raw, void *f_raw) {
    (void)sg_raw;
    NVGLFenceRec *f = (NVGLFenceRec *)f_raw;
    if (f) {
        f->signaled = true;
        f->status = 3u;
        f->cl_queue = nullptr;
        f->seq = 0;
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyFence(void *sg_raw, void *f_raw) {
    (void)sg_raw;
    free(f_raw);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldGetFenceStatus(void *sg_raw, void *f_raw) {
    (void)sg_raw;
    NVGLFenceRec *f = (NVGLFenceRec *)f_raw;
    if (!f || f->signaled || f->status >= 3u) {
        return 3; // COMPLETE
    }
    if (nvgl_cl_fence_is_complete(f)) {
        return 3; // COMPLETE
    }
    return (int)f->status;
}

extern "C" NVGL_EXPORT int gldSetFenceOnContext(void *ctx_raw, void *f_raw) {
    (void)ctx_raw;
    NVGLFenceRec *f = (NVGLFenceRec *)f_raw;
    if (f) {
        f->signaled = true;
        f->status = 3u;
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldWaitForFenceOnContext(void *ctx_raw, void *f_raw, uint64_t timeout_ns) {
    (void)ctx_raw; (void)f_raw; (void)timeout_ns;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldGetFenceProfilingInfo(void *sg_raw, void *f_raw, uint64_t *out_times) {
    (void)sg_raw;
    NVGLFenceRec *f = (NVGLFenceRec *)f_raw;
    if (out_times) {
        if (f) {
            memcpy(out_times, f->timestamps, sizeof(f->timestamps));
        } else {
            memset(out_times, 0, sizeof(uint64_t) * 4u);
        }
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldTestObject(void *ctx_raw, uint32_t type, void *obj) {
    (void)ctx_raw; (void)type; (void)obj;
    return 1; // Always complete (synchronous GPU wait per submission)
}

extern "C" NVGL_EXPORT int gldFlushObject(void *ctx_raw, uint32_t type, void *obj, uint32_t flags) {
    (void)ctx_raw; (void)type; (void)obj; (void)flags;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldFinishObject(void *ctx_raw, uint32_t type, void *obj) {
    (void)ctx_raw; (void)type; (void)obj;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldWaitForObject(void *ctx_raw, uint32_t type, void *obj) {
    (void)ctx_raw; (void)type; (void)obj;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldObjectPurgeable(void *ctx_raw, uint32_t type, void *obj, uint32_t option) {
    (void)ctx_raw; (void)type; (void)obj;
    return (int)option;
}

extern "C" NVGL_EXPORT int gldObjectUnpurgeable(void *ctx_raw, uint32_t type, void *obj, uint32_t option) {
    (void)ctx_raw; (void)type; (void)obj;
    return (int)option;
}

extern "C" NVGL_EXPORT int gldGetMemoryPlugin(void *sg_raw, void *obj, void **out_plugin) {
    (void)sg_raw; (void)obj;
    if (out_plugin) *out_plugin = nullptr;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldSetMemoryPlugin(void *sg_raw, void *obj, void *plugin) {
    (void)sg_raw; (void)obj; (void)plugin;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldTestMemoryPlugin(void *sg_raw, void *obj) {
    (void)sg_raw; (void)obj;
    return 1;
}

extern "C" NVGL_EXPORT int gldFlushMemoryPlugin(void *sg_raw, void *obj) {
    (void)sg_raw; (void)obj;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyMemoryPlugin(void *sg_raw, void *obj) {
    (void)sg_raw; (void)obj;
    return NVGL_CGL_NO_ERROR;
}
