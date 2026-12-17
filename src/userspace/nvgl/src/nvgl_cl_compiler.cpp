//
// nvgl_cl_compiler.cpp
// NVGLDriver - Native zero-Metal OpenCL 1.2 compiler (libGPUCompiler.dylib -> AIR -> nvair2nir -> SASS)
//

#include "nvgl/nvgl_cl_compiler.h"
#include "nvair_internal.hpp"

#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr const char *kGpuCompilerDylib =
    "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/Current/Libraries/libGPUCompiler.dylib";
constexpr const char *kLlvmDylib =
    "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/Current/Libraries/libLLVM.dylib";
constexpr const char *kClangLibRoot =
    "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/Current/Libraries/lib/clang";
constexpr const char *kDefaultTriple = "air64-apple-macosx15.0.0";
constexpr const char *kEntryPrefix = "__entry_";
constexpr size_t kEntryPrefixLen = 8;

struct GPUCompilerAPI {
    void *lib_gpucc = nullptr;
    void *lib_llvm = nullptr;

    // libGPUCompiler.dylib
    void *(*MTLGPUCompilerCreate)(bool debug_mode) = nullptr;
    void (*MTLGPUCompilerDestroy)(void *gpucc) = nullptr;
    bool (*MTLGPUCompilerSetTargetTriple)(void *gpucc, const char *triple) = nullptr;
    bool (*MTLGPUCompilerCompileFromSourceToBuffer)(void *gpucc,
                                                    void *llvm_ctx,
                                                    const char *source,
                                                    const char *const *headers,
                                                    const char *const *header_include_names,
                                                    size_t num_headers,
                                                    const char *options,
                                                    char **out_compile_log,
                                                    void **out_membuf) = nullptr;
    void *(*MTLObjectCreate)(void *membuf, void *llvm_ctx, char **out_err) = nullptr;
    void (*MTLObjectDestroy)(void *obj) = nullptr;
    bool (*MTLGPUCompilerLinkToBuffer)(void *gpucc,
                                       void *llvm_ctx,
                                       void **objects,
                                       size_t num_objects,
                                       const char *options,
                                       char **out_link_log,
                                       void **out_membuf) = nullptr;

    // libLLVM.dylib (required)
    void *(*LLVMContextCreate)(void) = nullptr;
    void (*LLVMContextDispose)(void *ctx) = nullptr;
    void *(*LLVMCreateMemoryBufferWithMemoryRangeCopy)(const char *data, size_t len, const char *name) = nullptr;
    const char *(*LLVMGetBufferStart)(void *membuf) = nullptr;
    size_t (*LLVMGetBufferSize)(void *membuf) = nullptr;
    void (*LLVMDisposeMemoryBuffer)(void *membuf) = nullptr;

    // libLLVM.dylib (optional metadata & target inspection)
    int (*LLVMParseBitcodeInContext)(void *ctx, void *membuf, void **out_module, char **out_message) = nullptr;
    void (*LLVMDisposeModule)(void *mod) = nullptr;
    void (*LLVMDisposeMessage)(char *msg) = nullptr;
    const char *(*LLVMGetTarget)(void *mod) = nullptr;
    void *(*LLVMGetNamedFunction)(void *mod, const char *name) = nullptr;
    void *(*LLVMGlobalCopyAllMetadata)(void *val, size_t *num_entries) = nullptr;
    void (*LLVMDisposeValueMetadataEntries)(void *entries) = nullptr;
    unsigned (*LLVMGetMDKindIDInContext)(void *ctx, const char *name, unsigned slen) = nullptr;
    unsigned (*LLVMValueMetadataEntriesGetKind)(void *entries, unsigned idx) = nullptr;
    void *(*LLVMValueMetadataEntriesGetMetadata)(void *entries, unsigned idx) = nullptr;
    void *(*LLVMMetadataAsValue)(void *ctx, void *md) = nullptr;
    unsigned (*LLVMGetMDNodeNumOperands)(void *val) = nullptr;
    void (*LLVMGetMDNodeOperands)(void *val, void **dest) = nullptr;
    void *(*LLVMIsAMDString)(void *val) = nullptr;
    const char *(*LLVMGetMDString)(void *val, unsigned *len) = nullptr;
    void *(*LLVMIsAConstantInt)(void *val) = nullptr;
    uint64_t (*LLVMConstIntGetZExtValue)(void *val) = nullptr;

    bool has_metadata_api = false;
};

struct CompilerState {
    bool init_attempted = false;
    bool available = false;
    GPUCompilerAPI api {};

    std::string target_triple = kDefaultTriple;

    std::string rt_opencl_path;
    std::vector<uint8_t> rt_opencl_bytes;

    std::string rt_opencl_fast_path;
    std::vector<uint8_t> rt_opencl_fast_bytes;

    std::string rt_metal_path;
    std::vector<uint8_t> rt_metal_bytes;
};

pthread_mutex_t g_cl_compiler_lock = PTHREAD_MUTEX_INITIALIZER;
CompilerState g_cl_state {};

struct ScopedMutex {
    pthread_mutex_t *m;
    explicit ScopedMutex(pthread_mutex_t *mtx) : m(mtx) { pthread_mutex_lock(m); }
    ~ScopedMutex() { pthread_mutex_unlock(m); }
    ScopedMutex(const ScopedMutex &) = delete;
    ScopedMutex &operator=(const ScopedMutex &) = delete;
};

template <typename T>
void resolve_sym(void *handle, const char *name, T &out) {
    out = handle ? reinterpret_cast<T>(dlsym(handle, name)) : nullptr;
}

char *alloc_cstr(const std::string &s) {
    char *p = static_cast<char *>(std::malloc(s.size() + 1));
    if (!p) {
        return nullptr;
    }
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

void set_out_log(char **out_log, const std::string &msg) {
    if (!out_log) {
        return;
    }
    if (msg.empty()) {
        *out_log = nullptr;
    } else {
        *out_log = alloc_cstr(msg);
    }
}

void copy_cstr(char *dst, size_t dst_size, const char *src) {
    if (!dst || dst_size == 0) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = std::strlen(src);
    if (len >= dst_size) {
        len = dst_size - 1;
    }
    std::memcpy(dst, src, len);
    dst[len] = '\0';
}

bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0) {
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), sz));
}

bool is_bitcode_magic(const uint8_t *p, size_t sz) {
    if (!p || sz < 4) {
        return false;
    }
    return (p[0] == 'B' && p[1] == 'C' && p[2] == 0xc0 && p[3] == 0xde) ||
           (p[0] == 0xde && p[1] == 0xc0 && p[2] == 0x17 && p[3] == 0x0b);
}

std::string discover_clang_darwin_dir() {
    DIR *dir = opendir(kClangLibRoot);
    if (!dir) {
        return {};
    }
    std::vector<std::string> candidates;
    while (struct dirent *ent = readdir(dir)) {
        if (!ent->d_name[0] || ent->d_name[0] == '.') {
            continue;
        }
        std::string darwin_dir = std::string(kClangLibRoot) + "/" + ent->d_name + "/lib/darwin";
        std::string rt_ocl = darwin_dir + "/libopencl_rt_osx.a";
        std::string rt_mtl = darwin_dir + "/libmetal_rt_osx.a";
        if (access(rt_ocl.c_str(), R_OK) == 0 && access(rt_mtl.c_str(), R_OK) == 0) {
            candidates.push_back(std::move(darwin_dir));
        }
    }
    closedir(dir);
    if (candidates.empty()) {
        return {};
    }
    std::sort(candidates.begin(), candidates.end());
    return candidates.back();
}

std::string detect_triple_from_archive_locked(const GPUCompilerAPI &api, const std::vector<uint8_t> &ar) {
    if (!api.LLVMParseBitcodeInContext || !api.LLVMDisposeModule || !api.LLVMGetTarget) {
        return kDefaultTriple;
    }
    if (ar.size() < 68 || std::memcmp(ar.data(), "!<arch>\n", 8) != 0) {
        return kDefaultTriple;
    }
    void *ctx = api.LLVMContextCreate();
    if (!ctx) {
        return kDefaultTriple;
    }

    std::string detected = kDefaultTriple;
    size_t off = 8;
    while (off + 60 <= ar.size()) {
        const char *hdr = reinterpret_cast<const char *>(ar.data() + off);
        if (hdr[58] != '`' || hdr[59] != '\n') {
            break;
        }
        char size_buf[11] {};
        std::memcpy(size_buf, hdr + 48, 10);
        const long long member_sz_ll = std::strtoll(size_buf, nullptr, 10);
        if (member_sz_ll < 0) {
            break;
        }
        const size_t member_sz = static_cast<size_t>(member_sz_ll);
        const size_t payload_off = off + 60;
        if (payload_off > ar.size() || member_sz > ar.size() - payload_off) {
            break;
        }

        const uint8_t *payload = ar.data() + payload_off;
        size_t payload_sz = member_sz;
        if (std::memcmp(hdr, "#1/", 3) == 0) {
            char nlen_buf[14] {};
            std::memcpy(nlen_buf, hdr + 3, 13);
            const long long nlen_ll = std::strtoll(nlen_buf, nullptr, 10);
            if (nlen_ll > 0 && static_cast<size_t>(nlen_ll) < payload_sz) {
                payload += static_cast<size_t>(nlen_ll);
                payload_sz -= static_cast<size_t>(nlen_ll);
            }
        }

        if (is_bitcode_magic(payload, payload_sz)) {
            void *mb = api.LLVMCreateMemoryBufferWithMemoryRangeCopy(
                reinterpret_cast<const char *>(payload), payload_sz, "rt_probe");
            if (mb) {
                void *mod = nullptr;
                char *err = nullptr;
                const int rc = api.LLVMParseBitcodeInContext(ctx, mb, &mod, &err);
                if (err && api.LLVMDisposeMessage) {
                    api.LLVMDisposeMessage(err);
                }
                api.LLVMDisposeMemoryBuffer(mb);
                if (rc == 0 && mod) {
                    const char *t = api.LLVMGetTarget(mod);
                    if (t && t[0]) {
                        std::string ts(t);
                        const size_t pos = ts.find("-apple-macosx");
                        if (pos != std::string::npos && ts.rfind("air64", 0) == 0) {
                            detected = "air64" + ts.substr(pos);
                        }
                    }
                    api.LLVMDisposeModule(mod);
                    break;
                }
            }
        }

        off = payload_off + member_sz;
        if (off & 1u) {
            ++off;
        }
    }

    api.LLVMContextDispose(ctx);
    return detected;
}

bool ensure_loaded_locked() {
    if (g_cl_state.init_attempted) {
        return g_cl_state.available;
    }
    g_cl_state.init_attempted = true;

    auto &api = g_cl_state.api;
    api.lib_gpucc = dlopen(kGpuCompilerDylib, RTLD_LAZY | RTLD_LOCAL);
    api.lib_llvm = dlopen(kLlvmDylib, RTLD_LAZY | RTLD_LOCAL);
    if (!api.lib_gpucc || !api.lib_llvm) {
        return false;
    }

    resolve_sym(api.lib_gpucc, "MTLGPUCompilerCreate", api.MTLGPUCompilerCreate);
    resolve_sym(api.lib_gpucc, "MTLGPUCompilerDestroy", api.MTLGPUCompilerDestroy);
    resolve_sym(api.lib_gpucc, "MTLGPUCompilerSetTargetTriple", api.MTLGPUCompilerSetTargetTriple);
    resolve_sym(api.lib_gpucc,
                "MTLGPUCompilerCompileFromSourceToBuffer",
                api.MTLGPUCompilerCompileFromSourceToBuffer);
    resolve_sym(api.lib_gpucc, "MTLObjectCreate", api.MTLObjectCreate);
    resolve_sym(api.lib_gpucc, "MTLObjectDestroy", api.MTLObjectDestroy);
    resolve_sym(api.lib_gpucc, "MTLGPUCompilerLinkToBuffer", api.MTLGPUCompilerLinkToBuffer);

    resolve_sym(api.lib_llvm, "LLVMContextCreate", api.LLVMContextCreate);
    resolve_sym(api.lib_llvm, "LLVMContextDispose", api.LLVMContextDispose);
    resolve_sym(api.lib_llvm,
                "LLVMCreateMemoryBufferWithMemoryRangeCopy",
                api.LLVMCreateMemoryBufferWithMemoryRangeCopy);
    resolve_sym(api.lib_llvm, "LLVMGetBufferStart", api.LLVMGetBufferStart);
    resolve_sym(api.lib_llvm, "LLVMGetBufferSize", api.LLVMGetBufferSize);
    resolve_sym(api.lib_llvm, "LLVMDisposeMemoryBuffer", api.LLVMDisposeMemoryBuffer);

    resolve_sym(api.lib_llvm, "LLVMParseBitcodeInContext", api.LLVMParseBitcodeInContext);
    resolve_sym(api.lib_llvm, "LLVMDisposeModule", api.LLVMDisposeModule);
    resolve_sym(api.lib_llvm, "LLVMDisposeMessage", api.LLVMDisposeMessage);
    resolve_sym(api.lib_llvm, "LLVMGetTarget", api.LLVMGetTarget);
    resolve_sym(api.lib_llvm, "LLVMGetNamedFunction", api.LLVMGetNamedFunction);
    resolve_sym(api.lib_llvm, "LLVMGlobalCopyAllMetadata", api.LLVMGlobalCopyAllMetadata);
    resolve_sym(api.lib_llvm, "LLVMDisposeValueMetadataEntries", api.LLVMDisposeValueMetadataEntries);
    resolve_sym(api.lib_llvm, "LLVMGetMDKindIDInContext", api.LLVMGetMDKindIDInContext);
    resolve_sym(api.lib_llvm, "LLVMValueMetadataEntriesGetKind", api.LLVMValueMetadataEntriesGetKind);
    resolve_sym(api.lib_llvm, "LLVMValueMetadataEntriesGetMetadata", api.LLVMValueMetadataEntriesGetMetadata);
    resolve_sym(api.lib_llvm, "LLVMMetadataAsValue", api.LLVMMetadataAsValue);
    resolve_sym(api.lib_llvm, "LLVMGetMDNodeNumOperands", api.LLVMGetMDNodeNumOperands);
    resolve_sym(api.lib_llvm, "LLVMGetMDNodeOperands", api.LLVMGetMDNodeOperands);
    resolve_sym(api.lib_llvm, "LLVMIsAMDString", api.LLVMIsAMDString);
    resolve_sym(api.lib_llvm, "LLVMGetMDString", api.LLVMGetMDString);
    resolve_sym(api.lib_llvm, "LLVMIsAConstantInt", api.LLVMIsAConstantInt);
    resolve_sym(api.lib_llvm, "LLVMConstIntGetZExtValue", api.LLVMConstIntGetZExtValue);

    api.has_metadata_api = api.LLVMParseBitcodeInContext && api.LLVMDisposeModule && api.LLVMGetNamedFunction &&
                           api.LLVMGlobalCopyAllMetadata && api.LLVMDisposeValueMetadataEntries &&
                           api.LLVMGetMDKindIDInContext && api.LLVMValueMetadataEntriesGetKind &&
                           api.LLVMValueMetadataEntriesGetMetadata && api.LLVMMetadataAsValue &&
                           api.LLVMGetMDNodeNumOperands && api.LLVMGetMDNodeOperands && api.LLVMIsAMDString &&
                           api.LLVMGetMDString && api.LLVMIsAConstantInt && api.LLVMConstIntGetZExtValue;

    const bool core_ok = api.MTLGPUCompilerCreate && api.MTLGPUCompilerDestroy &&
                         api.MTLGPUCompilerSetTargetTriple && api.MTLGPUCompilerCompileFromSourceToBuffer &&
                         api.MTLObjectCreate && api.MTLObjectDestroy && api.MTLGPUCompilerLinkToBuffer &&
                         api.LLVMContextCreate && api.LLVMContextDispose &&
                         api.LLVMCreateMemoryBufferWithMemoryRangeCopy && api.LLVMGetBufferStart &&
                         api.LLVMGetBufferSize && api.LLVMDisposeMemoryBuffer;
    if (!core_ok) {
        return false;
    }

    const std::string darwin_dir = discover_clang_darwin_dir();
    if (darwin_dir.empty()) {
        return false;
    }

    g_cl_state.rt_opencl_path = darwin_dir + "/libopencl_rt_osx.a";
    g_cl_state.rt_opencl_fast_path = darwin_dir + "/libopencl_rt_osx_fast-relaxed-math.a";
    g_cl_state.rt_metal_path = darwin_dir + "/libmetal_rt_osx.a";

    if (!read_file_bytes(g_cl_state.rt_opencl_path, g_cl_state.rt_opencl_bytes) ||
        !read_file_bytes(g_cl_state.rt_metal_path, g_cl_state.rt_metal_bytes)) {
        g_cl_state.rt_opencl_bytes.clear();
        g_cl_state.rt_metal_bytes.clear();
        return false;
    }
    if (!read_file_bytes(g_cl_state.rt_opencl_fast_path, g_cl_state.rt_opencl_fast_bytes)) {
        g_cl_state.rt_opencl_fast_bytes.clear();
    }

    g_cl_state.target_triple = detect_triple_from_archive_locked(api, g_cl_state.rt_opencl_bytes);
    g_cl_state.available = true;
    return true;
}

std::vector<std::string> tokenize_options(const char *options) {
    std::vector<std::string> tokens;
    if (!options || !options[0]) {
        return tokens;
    }
    const size_t n = std::strlen(options);
    size_t i = 0;
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(options[i]))) {
            ++i;
        }
        if (i >= n) {
            break;
        }
        std::string tok;
        char quote = 0;
        while (i < n) {
            const char c = options[i];
            if (quote) {
                if (c == '\\' && quote == '"' && i + 1 < n) {
                    tok.push_back(options[i + 1]);
                    i += 2;
                } else if (c == quote) {
                    quote = 0;
                    ++i;
                } else {
                    tok.push_back(c);
                    ++i;
                }
            } else {
                if (std::isspace(static_cast<unsigned char>(c))) {
                    break;
                }
                if (c == '"' || c == '\'') {
                    quote = c;
                    ++i;
                } else if (c == '\\' && i + 1 < n) {
                    tok.push_back(options[i + 1]);
                    i += 2;
                } else {
                    tok.push_back(c);
                    ++i;
                }
            }
        }
        if (!tok.empty()) {
            tokens.push_back(std::move(tok));
        }
    }
    return tokens;
}

std::string quote_option_token(const std::string &tok) {
    bool need_quote = false;
    for (char c : tok) {
        if (std::isspace(static_cast<unsigned char>(c)) || c == '"' || c == '\'' || c == '\\') {
            need_quote = true;
            break;
        }
    }
    if (!need_quote) {
        return tok;
    }
    std::string out;
    out.reserve(tok.size() + 4);
    out.push_back('"');
    for (char c : tok) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

bool has_fast_relaxed_math_option(const char *user_options) {
    const auto tokens = tokenize_options(user_options);
    for (const auto &t : tokens) {
        if (t == "-cl-fast-relaxed-math") {
            return true;
        }
    }
    return false;
}

std::string build_compile_options(const char *user_options) {
    const auto tokens = tokenize_options(user_options);
    std::string cl_std = "-cl-std=CL1.2";
    std::vector<std::string> filtered;
    filtered.reserve(tokens.size());

    // First scan for -cl-std= so we know whether CL1.1 is selected.
    for (const auto &tok : tokens) {
        if (tok == "-cl-std=CL1.1") {
            cl_std = "-cl-std=CL1.1";
        } else if (tok == "-cl-std=CL1.2") {
            cl_std = "-cl-std=CL1.2";
        } else if (tok == "-cl-std=CL1.0") {
            cl_std = "-cl-std=CL1.1";
        }
    }

    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string &tok = tokens[i];
        // Preprocessor macros and include paths (-D, -I, -U)
        if (tok == "-D" || tok == "-I" || tok == "-U") {
            if (i + 1 < tokens.size()) {
                filtered.push_back(tok);
                filtered.push_back(tokens[++i]);
            }
            continue;
        }
        if ((tok.rfind("-D", 0) == 0 || tok.rfind("-I", 0) == 0 || tok.rfind("-U", 0) == 0) && tok.size() > 2) {
            filtered.push_back(tok);
            continue;
        }

        // Skip flags that take a following argument and would conflict with our controlled frontend/target.
        if (tok == "-x" || tok == "-target" || tok == "-triple" || tok == "-o") {
            if (i + 1 < tokens.size()) {
                ++i;
            }
            continue;
        }

        // Handled via cl_std above or always prepended.
        if (tok.rfind("-cl-std=", 0) == 0 || tok == "-cl-kernel-arg-info") {
            continue;
        }

        // Link-only OpenCL 1.2 options must not be passed to clang compile.
        if (tok == "-create-library" || tok == "-enable-link-options") {
            continue;
        }

        // Deprecated in CL 1.2 (causes clang warning which breaks -Werror); only allow under CL 1.1.
        if (tok == "-cl-strict-aliasing") {
            if (cl_std == "-cl-std=CL1.1") {
                filtered.push_back(tok);
            }
            continue;
        }

        // Valid OpenCL 1.2 math/optimization/warning flags accepted by GPUCompiler clang.
        if (tok == "-cl-fast-relaxed-math" || tok == "-cl-mad-enable" || tok == "-cl-no-signed-zeros" ||
            tok == "-cl-unsafe-math-optimizations" || tok == "-cl-finite-math-only" ||
            tok == "-cl-single-precision-constant" || tok == "-cl-denorms-are-zero" || tok == "-cl-opt-disable" ||
            tok == "-cl-fp32-correctly-rounded-divide-sqrt" || tok == "-cl-uniform-work-group-size" || tok == "-w" ||
            tok == "-Werror" || tok == "-O0" || tok == "-O1" || tok == "-O2" || tok == "-O3" || tok == "-Os" ||
            tok.rfind("-W", 0) == 0) {
            filtered.push_back(tok);
            continue;
        }

        // Strip unknown / Apple-internal / vendor flags (e.g., -g, -cl-nv-*, -cl-auto-vectorize-*) safely.
    }

    std::string out = "-x cl ";
    out += cl_std;
    out += " -finclude-default-header"
           " -fapplecl-lax-vector-conversions"
           " -fapplecl-functional-casts"
           " -fapplecl-inline-definitions"
           " -cl-kernel-arg-info";

    for (const auto &tok : filtered) {
        out.push_back(' ');
        out += quote_option_token(tok);
    }
    return out;
}

uint32_t parse_type_qual_mask(const std::string &qual_str) {
    uint32_t mask = NVGL_CL_ARG_TYPE_NONE;
    size_t i = 0;
    const size_t n = qual_str.size();
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(qual_str[i]))) {
            ++i;
        }
        size_t start = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(qual_str[i]))) {
            ++i;
        }
        if (i > start) {
            const std::string word = qual_str.substr(start, i - start);
            if (word == "const") {
                mask |= NVGL_CL_ARG_TYPE_CONST;
            } else if (word == "restrict") {
                mask |= NVGL_CL_ARG_TYPE_RESTRICT;
            } else if (word == "volatile") {
                mask |= NVGL_CL_ARG_TYPE_VOLATILE;
            }
        }
    }
    return mask;
}

uint32_t map_llvm_addr_space(uint64_t addr) {
    switch (addr) {
    case 0:
        return NVGL_CL_ARG_ADDR_PRIVATE;
    case 1:
        return NVGL_CL_ARG_ADDR_GLOBAL;
    case 2:
        return NVGL_CL_ARG_ADDR_CONSTANT;
    case 3:
        return NVGL_CL_ARG_ADDR_LOCAL;
    default:
        return NVGL_CL_ARG_ADDR_PRIVATE;
    }
}

uint32_t map_access_qual_str(const std::string &s) {
    if (s == "read_only") {
        return NVGL_CL_ARG_ACCESS_READ_ONLY;
    }
    if (s == "write_only") {
        return NVGL_CL_ARG_ACCESS_WRITE_ONLY;
    }
    if (s == "read_write") {
        return NVGL_CL_ARG_ACCESS_READ_WRITE;
    }
    return NVGL_CL_ARG_ACCESS_NONE;
}

void enrich_kernel_from_llvm_metadata_locked(const GPUCompilerAPI &api,
                                             const uint8_t *bc_ptr,
                                             size_t bc_size,
                                             NVGLCLKernelInfo &info) {
    if (!api.has_metadata_api || !bc_ptr || bc_size < 4 || !is_bitcode_magic(bc_ptr, bc_size)) {
        return;
    }
    void *ctx = api.LLVMContextCreate();
    if (!ctx) {
        return;
    }
    void *mb = api.LLVMCreateMemoryBufferWithMemoryRangeCopy(
        reinterpret_cast<const char *>(bc_ptr), bc_size, "air_inspect");
    if (!mb) {
        api.LLVMContextDispose(ctx);
        return;
    }
    void *mod = nullptr;
    char *parse_err = nullptr;
    const int rc = api.LLVMParseBitcodeInContext(ctx, mb, &mod, &parse_err);
    if (parse_err && api.LLVMDisposeMessage) {
        api.LLVMDisposeMessage(parse_err);
    }
    api.LLVMDisposeMemoryBuffer(mb);
    if (rc != 0 || !mod) {
        api.LLVMContextDispose(ctx);
        return;
    }

    void *fn = api.LLVMGetNamedFunction(mod, info.air_entry_name);
    if (!fn && info.name[0]) {
        fn = api.LLVMGetNamedFunction(mod, info.name);
    }
    if (!fn) {
        api.LLVMDisposeModule(mod);
        api.LLVMContextDispose(ctx);
        return;
    }

    size_t md_count = 0;
    void *entries = api.LLVMGlobalCopyAllMetadata(fn, &md_count);
    if (!entries || md_count == 0) {
        if (entries) {
            api.LLVMDisposeValueMetadataEntries(entries);
        }
        api.LLVMDisposeModule(mod);
        api.LLVMContextDispose(ctx);
        return;
    }

    auto find_md_node = [&](const char *key) -> void * {
        const unsigned kid = api.LLVMGetMDKindIDInContext(ctx, key, static_cast<unsigned>(std::strlen(key)));
        for (size_t i = 0; i < md_count; ++i) {
            if (api.LLVMValueMetadataEntriesGetKind(entries, static_cast<unsigned>(i)) == kid) {
                void *md = api.LLVMValueMetadataEntriesGetMetadata(entries, static_cast<unsigned>(i));
                return md ? api.LLVMMetadataAsValue(ctx, md) : nullptr;
            }
        }
        return nullptr;
    };

    auto read_md_strings = [&](const char *key, std::vector<std::string> &out) -> bool {
        out.clear();
        void *node = find_md_node(key);
        if (!node) {
            return false;
        }
        const unsigned cnt = api.LLVMGetMDNodeNumOperands(node);
        if (cnt == 0 || cnt > 64u) {
            return false;
        }
        std::vector<void *> ops(cnt);
        api.LLVMGetMDNodeOperands(node, ops.data());
        out.reserve(cnt);
        for (void *op : ops) {
            if (!op || !api.LLVMIsAMDString(op)) {
                return false;
            }
            unsigned slen = 0;
            const char *s = api.LLVMGetMDString(op, &slen);
            out.emplace_back(s ? s : "", s ? slen : 0);
        }
        return true;
    };

    auto read_md_u64s = [&](const char *key, std::vector<uint64_t> &out) -> bool {
        out.clear();
        void *node = find_md_node(key);
        if (!node) {
            return false;
        }
        const unsigned cnt = api.LLVMGetMDNodeNumOperands(node);
        if (cnt == 0 || cnt > 64u) {
            return false;
        }
        std::vector<void *> ops(cnt);
        api.LLVMGetMDNodeOperands(node, ops.data());
        out.reserve(cnt);
        for (void *op : ops) {
            if (!op || !api.LLVMIsAConstantInt(op)) {
                return false;
            }
            out.push_back(api.LLVMConstIntGetZExtValue(op));
        }
        return true;
    };

    std::vector<uint64_t> addr_spaces;
    std::vector<std::string> access_quals;
    std::vector<std::string> type_names;
    std::vector<std::string> type_quals;
    std::vector<std::string> arg_names;
    std::vector<uint64_t> reqd_wg;

    const bool has_addr = read_md_u64s("kernel_arg_addr_space", addr_spaces);
    const bool has_access = read_md_strings("kernel_arg_access_qual", access_quals);
    const bool has_types = read_md_strings("kernel_arg_type", type_names);
    const bool has_tquals = read_md_strings("kernel_arg_type_qual", type_quals);
    const bool has_names = read_md_strings("kernel_arg_name", arg_names);

    if (info.num_args == 0) {
        size_t inferred = 0;
        if (has_addr) {
            inferred = addr_spaces.size();
        } else if (has_types) {
            inferred = type_names.size();
        } else if (has_names) {
            inferred = arg_names.size();
        }
        info.num_args = static_cast<uint32_t>(std::min<size_t>(inferred, 64u));
        for (uint32_t i = 0; i < info.num_args; ++i) {
            info.args[i].slot = i;
            info.args[i].address_qualifier = NVGL_CL_ARG_ADDR_PRIVATE;
            info.args[i].access_qualifier = NVGL_CL_ARG_ACCESS_NONE;
            info.args[i].type_qualifier = NVGL_CL_ARG_TYPE_NONE;
            info.args[i].kind = NVGL_CL_ARG_SCALAR;
        }
    }

    for (uint32_t i = 0; i < info.num_args; ++i) {
        NVGLCLKernelArgMeta &arg = info.args[i];
        if (has_names && i < arg_names.size() && !arg_names[i].empty()) {
            copy_cstr(arg.name, sizeof(arg.name), arg_names[i].c_str());
        }
        if (has_types && i < type_names.size() && !type_names[i].empty()) {
            copy_cstr(arg.type_name, sizeof(arg.type_name), type_names[i].c_str());
        }
        if (has_tquals && i < type_quals.size()) {
            arg.type_qualifier = parse_type_qual_mask(type_quals[i]);
        }
        if (has_access && i < access_quals.size()) {
            arg.access_qualifier = map_access_qual_str(access_quals[i]);
        }
        if (has_addr && i < addr_spaces.size()) {
            const uint64_t as = addr_spaces[i];
            arg.address_qualifier = map_llvm_addr_space(as);
            // Distinguish __constant T* (BUFFER) vs by-value scalar/struct (SCALAR), which both lower to AIR buffer addrspace(2).
            if (arg.kind == NVGL_CL_ARG_BUFFER || arg.kind == NVGL_CL_ARG_SCALAR) {
                if (as == 0) {
                    arg.kind = NVGL_CL_ARG_SCALAR;
                } else if (as == 1 || as == 2) {
                    arg.kind = NVGL_CL_ARG_BUFFER;
                    arg.byte_size = 0;
                } else if (as == 3) {
                    arg.kind = NVGL_CL_ARG_LOCAL;
                    arg.byte_size = 0;
                }
            }
        }
    }

    if (!info.has_reqd_work_group_size && read_md_u64s("reqd_work_group_size", reqd_wg) && reqd_wg.size() == 3) {
        info.reqd_work_group_size[0] = static_cast<uint32_t>(reqd_wg[0]);
        info.reqd_work_group_size[1] = static_cast<uint32_t>(reqd_wg[1]);
        info.reqd_work_group_size[2] = static_cast<uint32_t>(reqd_wg[2]);
        info.has_reqd_work_group_size = true;
    }

    api.LLVMDisposeValueMetadataEntries(entries);
    api.LLVMDisposeModule(mod);
    api.LLVMContextDispose(ctx);
}

} // namespace

extern "C" {

bool nvgl_cl_compiler_available(void) {
    ScopedMutex guard(&g_cl_compiler_lock);
    return ensure_loaded_locked();
}

bool nvgl_cl_compile_source_to_bc(const char *source,
                                  size_t source_len,
                                  const char *const *headers,
                                  const char *const *header_names,
                                  size_t num_headers,
                                  const char *user_options,
                                  uint8_t **out_bc,
                                  size_t *out_bc_size,
                                  char **out_log) {
    if (out_bc) {
        *out_bc = nullptr;
    }
    if (out_bc_size) {
        *out_bc_size = 0;
    }
    if (out_log) {
        *out_log = nullptr;
    }

    if (!source || source_len == 0 || !out_bc || !out_bc_size) {
        set_out_log(out_log, "nvgl_cl_compile_source_to_bc: invalid arguments");
        return false;
    }
    if (num_headers > 0 && (!headers || !header_names)) {
        set_out_log(out_log, "nvgl_cl_compile_source_to_bc: missing headers or header names");
        return false;
    }

    // Copy into NUL-terminated buffer to safely support non-NUL-terminated source inputs.
    std::string src_copy(source, source_len);
    const std::string opts_str = build_compile_options(user_options);

    ScopedMutex guard(&g_cl_compiler_lock);
    if (!ensure_loaded_locked()) {
        set_out_log(out_log, "nvgl_cl_compile_source_to_bc: GPUCompiler.framework unavailable");
        return false;
    }

    const auto &api = g_cl_state.api;
    void *llvm_ctx = api.LLVMContextCreate();
    if (!llvm_ctx) {
        set_out_log(out_log, "nvgl_cl_compile_source_to_bc: LLVMContextCreate failed");
        return false;
    }
    void *comp = api.MTLGPUCompilerCreate(false);
    if (!comp) {
        api.LLVMContextDispose(llvm_ctx);
        set_out_log(out_log, "nvgl_cl_compile_source_to_bc: MTLGPUCompilerCreate failed");
        return false;
    }

    api.MTLGPUCompilerSetTargetTriple(comp, g_cl_state.target_triple.c_str());

    char *compile_log = nullptr;
    void *out_membuf = nullptr;
    const bool ok = api.MTLGPUCompilerCompileFromSourceToBuffer(
        comp,
        llvm_ctx,
        src_copy.c_str(),
        num_headers ? headers : nullptr,
        num_headers ? header_names : nullptr,
        num_headers,
        opts_str.c_str(),
        &compile_log,
        &out_membuf);

    if (compile_log) {
        if (out_log && compile_log[0]) {
            *out_log = alloc_cstr(compile_log);
        }
        std::free(compile_log);
    }

    bool result = false;
    if (ok && out_membuf) {
        const char *start = api.LLVMGetBufferStart(out_membuf);
        const size_t sz = api.LLVMGetBufferSize(out_membuf);
        if (start && sz > 0) {
            uint8_t *buf = static_cast<uint8_t *>(std::malloc(sz));
            if (buf) {
                std::memcpy(buf, start, sz);
                *out_bc = buf;
                *out_bc_size = sz;
                result = true;
            } else {
                if (out_log && !*out_log) {
                    set_out_log(out_log, "nvgl_cl_compile_source_to_bc: out of memory");
                }
            }
        }
    }

    if (out_membuf) {
        api.LLVMDisposeMemoryBuffer(out_membuf);
    }
    api.MTLGPUCompilerDestroy(comp);
    api.LLVMContextDispose(llvm_ctx);
    return result;
}

bool nvgl_cl_link_bc_to_metallib(const uint8_t *const *bc_objs,
                                 const size_t *bc_sizes,
                                 size_t num_objs,
                                 const char *user_options,
                                 uint8_t **out_mtlb,
                                 size_t *out_mtlb_size,
                                 char **out_log) {
    if (out_mtlb) {
        *out_mtlb = nullptr;
    }
    if (out_mtlb_size) {
        *out_mtlb_size = 0;
    }
    if (out_log) {
        *out_log = nullptr;
    }

    if (!bc_objs || !bc_sizes || num_objs == 0 || !out_mtlb || !out_mtlb_size) {
        set_out_log(out_log, "nvgl_cl_link_bc_to_metallib: invalid arguments");
        return false;
    }
    for (size_t i = 0; i < num_objs; ++i) {
        if (!bc_objs[i] || bc_sizes[i] == 0) {
            set_out_log(out_log, "nvgl_cl_link_bc_to_metallib: empty bitcode object");
            return false;
        }
    }

    const bool fast_math = has_fast_relaxed_math_option(user_options);

    ScopedMutex guard(&g_cl_compiler_lock);
    if (!ensure_loaded_locked()) {
        set_out_log(out_log, "nvgl_cl_link_bc_to_metallib: GPUCompiler.framework unavailable");
        return false;
    }

    const auto &api = g_cl_state.api;
    void *llvm_ctx = api.LLVMContextCreate();
    if (!llvm_ctx) {
        set_out_log(out_log, "nvgl_cl_link_bc_to_metallib: LLVMContextCreate failed");
        return false;
    }
    void *comp = api.MTLGPUCompilerCreate(false);
    if (!comp) {
        api.LLVMContextDispose(llvm_ctx);
        set_out_log(out_log, "nvgl_cl_link_bc_to_metallib: MTLGPUCompilerCreate failed");
        return false;
    }

    api.MTLGPUCompilerSetTargetTriple(comp, g_cl_state.target_triple.c_str());

    std::vector<void *> objects;
    objects.reserve(num_objs + 2);
    std::string obj_err_msg;

    auto append_object = [&](const uint8_t *bytes, size_t size, const char *name) -> bool {
        void *mb = api.LLVMCreateMemoryBufferWithMemoryRangeCopy(
            reinterpret_cast<const char *>(bytes), size, name);
        if (!mb) {
            obj_err_msg = std::string("LLVMCreateMemoryBufferWithMemoryRangeCopy failed for ") + name;
            return false;
        }
        char *err = nullptr;
        // CRITICAL: parameter order is (membuf, llvm_ctx, &err); MTLObjectCreate takes ownership of membuf.
        void *obj = api.MTLObjectCreate(mb, llvm_ctx, &err);
        if (err) {
            if (err[0]) {
                obj_err_msg = err;
            }
            std::free(err);
        }
        if (!obj) {
            if (obj_err_msg.empty()) {
                obj_err_msg = std::string("MTLObjectCreate failed for ") + name;
            }
            return false;
        }
        objects.push_back(obj);
        return true;
    };

    bool prep_ok = true;
    for (size_t i = 0; i < num_objs && prep_ok; ++i) {
        char obj_name[32];
        std::snprintf(obj_name, sizeof(obj_name), "user_%zu.air", i);
        prep_ok = append_object(bc_objs[i], bc_sizes[i], obj_name);
    }

    // NOTE: Archive memory buffers MUST be named with their full filesystem path for libGPUCompiler's linker.
    if (prep_ok) {
        const bool use_fast = fast_math && !g_cl_state.rt_opencl_fast_bytes.empty();
        const auto &rt_bytes = use_fast ? g_cl_state.rt_opencl_fast_bytes : g_cl_state.rt_opencl_bytes;
        const auto &rt_path = use_fast ? g_cl_state.rt_opencl_fast_path : g_cl_state.rt_opencl_path;
        prep_ok = append_object(rt_bytes.data(), rt_bytes.size(), rt_path.c_str());
    }
    if (prep_ok) {
        prep_ok = append_object(
            g_cl_state.rt_metal_bytes.data(), g_cl_state.rt_metal_bytes.size(), g_cl_state.rt_metal_path.c_str());
    }

    if (!prep_ok) {
        // Only destroy objects on error BEFORE MTLGPUCompilerLinkToBuffer is invoked.
        for (void *o : objects) {
            api.MTLObjectDestroy(o);
        }
        api.MTLGPUCompilerDestroy(comp);
        api.LLVMContextDispose(llvm_ctx);
        set_out_log(out_log, obj_err_msg);
        return false;
    }

    char *link_log = nullptr;
    void *out_membuf = nullptr;
    // CRITICAL: MTLGPUCompilerLinkToBuffer takes ownership of ALL objects[] — NEVER call MTLObjectDestroy after this!
    const bool ok = api.MTLGPUCompilerLinkToBuffer(
        comp, llvm_ctx, objects.data(), objects.size(), "", &link_log, &out_membuf);

    if (link_log) {
        if (out_log && link_log[0]) {
            *out_log = alloc_cstr(link_log);
        }
        std::free(link_log);
    }

    bool result = false;
    if (ok && out_membuf) {
        const char *start = api.LLVMGetBufferStart(out_membuf);
        const size_t sz = api.LLVMGetBufferSize(out_membuf);
        if (start && sz >= 4 && std::memcmp(start, "MTLB", 4) == 0) {
            uint8_t *buf = static_cast<uint8_t *>(std::malloc(sz));
            if (buf) {
                std::memcpy(buf, start, sz);
                *out_mtlb = buf;
                *out_mtlb_size = sz;
                result = true;
            } else if (out_log && !*out_log) {
                set_out_log(out_log, "nvgl_cl_link_bc_to_metallib: out of memory");
            }
        } else if (out_log && !*out_log) {
            set_out_log(out_log, "nvgl_cl_link_bc_to_metallib: linker output is not a valid MTLB metallib");
        }
    }

    if (out_membuf) {
        api.LLVMDisposeMemoryBuffer(out_membuf);
    }
    api.MTLGPUCompilerDestroy(comp);
    api.LLVMContextDispose(llvm_ctx);
    return result;
}

bool nvgl_cl_build_source_to_metallib(const char *source,
                                      size_t source_len,
                                      const char *const *headers,
                                      const char *const *header_names,
                                      size_t num_headers,
                                      const char *user_options,
                                      uint8_t **out_mtlb,
                                      size_t *out_mtlb_size,
                                      char **out_log) {
    if (out_mtlb) {
        *out_mtlb = nullptr;
    }
    if (out_mtlb_size) {
        *out_mtlb_size = 0;
    }
    if (out_log) {
        *out_log = nullptr;
    }

    uint8_t *bc = nullptr;
    size_t bc_size = 0;
    char *compile_log = nullptr;
    const bool compile_ok = nvgl_cl_compile_source_to_bc(
        source, source_len, headers, header_names, num_headers, user_options, &bc, &bc_size, out_log ? &compile_log : nullptr);
    if (!compile_ok) {
        if (out_log) {
            *out_log = compile_log;
        }
        nvgl_cl_free(bc);
        return false;
    }

    char *link_log = nullptr;
    const uint8_t *objs[1] = {bc};
    const size_t sizes[1] = {bc_size};
    const bool link_ok = nvgl_cl_link_bc_to_metallib(
        objs, sizes, 1, user_options, out_mtlb, out_mtlb_size, out_log ? &link_log : nullptr);
    nvgl_cl_free(bc);

    if (out_log) {
        if (compile_log && link_log) {
            std::string combined(compile_log);
            if (!combined.empty() && combined.back() != '\n') {
                combined.push_back('\n');
            }
            combined += link_log;
            *out_log = alloc_cstr(combined);
            nvgl_cl_free(compile_log);
            nvgl_cl_free(link_log);
        } else if (link_log) {
            *out_log = link_log;
        } else {
            *out_log = compile_log;
        }
    }
    return link_ok;
}

bool nvgl_cl_inspect_metallib(const uint8_t *mtlb,
                              size_t mtlb_size,
                              NVGLCLKernelInfo **out_kernels,
                              uint32_t *out_count) {
    if (out_kernels) {
        *out_kernels = nullptr;
    }
    if (out_count) {
        *out_count = 0;
    }
    if (!mtlb || mtlb_size < 88 || !out_kernels || !out_count) {
        return false;
    }

    std::vector<nvair::MetallibSlice> slices;
    std::string err;
    if (nvair::parse_metallib_container(mtlb, mtlb_size, slices, err) != NVAIR_OK) {
        return false;
    }

    std::vector<const nvair::MetallibSlice *> compute_slices;
    compute_slices.reserve(slices.size());
    for (const auto &sl : slices) {
        if (sl.entry.stage == NVAIR_STAGE_COMPUTE) {
            compute_slices.push_back(&sl);
        }
    }

    if (compute_slices.empty()) {
        *out_kernels = nullptr;
        *out_count = 0;
        return true;
    }

    auto *kernels = static_cast<NVGLCLKernelInfo *>(std::calloc(compute_slices.size(), sizeof(NVGLCLKernelInfo)));
    if (!kernels) {
        return false;
    }

    for (size_t ki = 0; ki < compute_slices.size(); ++ki) {
        const nvair::MetallibSlice &sl = *compute_slices[ki];
        NVGLCLKernelInfo &info = kernels[ki];

        copy_cstr(info.air_entry_name, sizeof(info.air_entry_name), sl.entry.name);
        if (std::strncmp(sl.entry.name, kEntryPrefix, kEntryPrefixLen) == 0 && sl.entry.name[kEntryPrefixLen] != '\0') {
            copy_cstr(info.name, sizeof(info.name), sl.entry.name + kEntryPrefixLen);
        } else {
            copy_cstr(info.name, sizeof(info.name), sl.entry.name);
        }

        // Parse AIR bitcode metadata via nvair2nir's pure C++ parser.
        nvair::AirModule mod;
        std::vector<nvair::AirEntryPoint> entries;
        if (sl.bitcode_ptr && sl.bitcode_size >= 4 &&
            nvair::parse_llvm_bitcode(sl.bitcode_ptr, sl.bitcode_size, mod, err) == NVAIR_OK &&
            nvair::decode_air_entry_points(mod, entries, err) == NVAIR_OK && !entries.empty()) {
            const nvair::AirEntryPoint *chosen = &entries[0];
            for (const auto &ep : entries) {
                if (ep.name == sl.entry.name) {
                    chosen = &ep;
                    break;
                }
            }

            if (chosen->has_fixed_workgroup_size) {
                info.has_reqd_work_group_size = true;
                info.reqd_work_group_size[0] = chosen->workgroup_size[0];
                info.reqd_work_group_size[1] = chosen->workgroup_size[1];
                info.reqd_work_group_size[2] = chosen->workgroup_size[2];
            }

            const size_t n_args = std::min<size_t>(chosen->args.size(), 64u);
            info.num_args = static_cast<uint32_t>(n_args);
            for (size_t ai = 0; ai < n_args; ++ai) {
                const nvair::AirArgDesc &ad = chosen->args[ai];
                NVGLCLKernelArgMeta &dst = info.args[ai];

                if (!ad.name.empty()) {
                    copy_cstr(dst.name, sizeof(dst.name), ad.name.c_str());
                } else {
                    std::snprintf(dst.name, sizeof(dst.name), "arg%zu", ai);
                }
                if (!ad.type_name.empty()) {
                    copy_cstr(dst.type_name, sizeof(dst.type_name), ad.type_name.c_str());
                }

                dst.type_qualifier = NVGL_CL_ARG_TYPE_NONE;
                dst.access_qualifier = NVGL_CL_ARG_ACCESS_NONE;
                dst.byte_size = 0;

                switch (ad.semantic) {
                case nvair::ArgSemantic::Buffer:
                    dst.slot = NVAIR_CL_USER_BUFFER_BASE + ad.location_index;
                    if (ad.address_space == 1u) {
                        dst.kind = NVGL_CL_ARG_BUFFER;
                        dst.address_qualifier = NVGL_CL_ARG_ADDR_GLOBAL;
                    } else if (ad.address_space == 2u) {
                        // In AIR, both __constant T* and by-value scalar/struct use addrspace 2.
                        // Default to SCALAR unless LLVM metadata marks kernel_arg_addr_space == 2.
                        const bool looks_pointer = ad.type_name.find('*') != std::string::npos;
                        if (looks_pointer) {
                            dst.kind = NVGL_CL_ARG_BUFFER;
                            dst.address_qualifier = NVGL_CL_ARG_ADDR_CONSTANT;
                        } else {
                            dst.kind = NVGL_CL_ARG_SCALAR;
                            dst.address_qualifier = NVGL_CL_ARG_ADDR_PRIVATE;
                            dst.byte_size = ad.buffer_size ? ad.buffer_size : ad.elem_size;
                        }
                    } else {
                        dst.kind = NVGL_CL_ARG_BUFFER;
                        dst.address_qualifier = NVGL_CL_ARG_ADDR_GLOBAL;
                    }
                    break;
                case nvair::ArgSemantic::Threadgroup:
                    dst.kind = NVGL_CL_ARG_LOCAL;
                    dst.address_qualifier = NVGL_CL_ARG_ADDR_LOCAL;
                    dst.slot = ad.location_index;
                    break;
                case nvair::ArgSemantic::Texture:
                    dst.kind = NVGL_CL_ARG_IMAGE;
                    dst.address_qualifier = NVGL_CL_ARG_ADDR_GLOBAL;
                    dst.slot = ad.location_index;
                    if (ad.access == NVAIR_ACCESS_WRITE) {
                        dst.access_qualifier = NVGL_CL_ARG_ACCESS_WRITE_ONLY;
                    } else if (ad.access == NVAIR_ACCESS_READ_WRITE) {
                        dst.access_qualifier = NVGL_CL_ARG_ACCESS_READ_WRITE;
                    } else {
                        dst.access_qualifier = NVGL_CL_ARG_ACCESS_READ_ONLY;
                    }
                    break;
                case nvair::ArgSemantic::Sampler:
                    dst.kind = NVGL_CL_ARG_SAMPLER;
                    dst.address_qualifier = NVGL_CL_ARG_ADDR_PRIVATE;
                    dst.slot = ad.location_index;
                    break;
                default:
                    dst.kind = NVGL_CL_ARG_SCALAR;
                    dst.address_qualifier = NVGL_CL_ARG_ADDR_PRIVATE;
                    dst.byte_size = ad.buffer_size ? ad.buffer_size : ad.elem_size;
                    dst.slot = static_cast<uint32_t>(ai);
                    break;
                }
            }
        }

        // Enrich with OpenCL kernel_arg_* LLVM function metadata when libLLVM.dylib is available.
        {
            ScopedMutex guard(&g_cl_compiler_lock);
            if (ensure_loaded_locked()) {
                enrich_kernel_from_llvm_metadata_locked(g_cl_state.api, sl.bitcode_ptr, sl.bitcode_size, info);
            }
        }
    }

    *out_kernels = kernels;
    *out_count = static_cast<uint32_t>(compute_slices.size());
    return true;
}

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
                                           NVAirShaderResult **out_result) {
    if (!nvair || !mtlb || mtlb_size < 88 || !kernel_name || !kernel_name[0] || !out_result) {
        return NVAIR_ERR_INVALID_ARG;
    }
    *out_result = nullptr;

    const bool already_prefixed = std::strncmp(kernel_name, kEntryPrefix, kEntryPrefixLen) == 0;
    std::string entry_name = already_prefixed ? std::string(kernel_name) : (std::string(kEntryPrefix) + kernel_name);

    NVAirCompileOptions opts {};
    opts.entry_name = entry_name.c_str();
    opts.opencl_mode = true;
    opts.opencl_zero_global_offset = zero_global_offset;
    opts.opencl_scalar_arg_mask = scalar_arg_mask;
    opts.nonuniform_dispatch = nonuniform_dispatch;
    opts.disable_smem_scratch = disable_smem_scratch;
    opts.max_total_threads_per_threadgroup = max_threads_override;
    opts.cache_dir = (cache_dir && cache_dir[0]) ? cache_dir : nullptr;
    if (wg_override) {
        opts.workgroup_size_override[0] = wg_override[0];
        opts.workgroup_size_override[1] = wg_override[1];
        opts.workgroup_size_override[2] = wg_override[2];
    }

    NVAirStatus st = nvair_compile_metallib(nvair, mtlb, mtlb_size, &opts, out_result);
    if (st == NVAIR_ERR_ENTRY_NOT_FOUND && !already_prefixed) {
        if (*out_result) {
            nvair_result_destroy(*out_result);
            *out_result = nullptr;
        }
        opts.entry_name = kernel_name;
        st = nvair_compile_metallib(nvair, mtlb, mtlb_size, &opts, out_result);
    }
    return st;
}

void nvgl_cl_free(void *ptr) {
    std::free(ptr);
}

} // extern "C"
