//
// nvair_internal.hpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVAIR2NIR_INTERNAL_HPP
#define NVAIR2NIR_INTERNAL_HPP

#include "nvair2nir/nvair2nir.h"

#include <atomic>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nvair {

static constexpr uint32_t kMaxSectionBytes = 64u * 1024u * 1024u;
static constexpr uint32_t kInvalidId = UINT32_MAX;

enum class TypeKind : uint8_t {
    Void = 0,
    Half,
    Float,
    Double,
    BFloat,
    Integer,
    Pointer,
    OpaquePointer,
    Vector,
    Array,
    Struct,
    Function,
    Label,
    Metadata,
    Token,
    Opaque,
};

struct AirType {
    TypeKind kind = TypeKind::Void;
    uint32_t bit_width = 0;
    uint32_t addrspace = 0;
    uint32_t elem_type = kInvalidId;
    uint64_t num_elems = 0;
    uint32_t ret_type = kInvalidId;
    bool is_packed = false;
    bool is_vararg = false;
    std::string name;
    std::vector<uint32_t> fields;
};

enum class ValueKind : uint8_t {
    Unknown = 0,
    GlobalVar,
    Function,
    Argument,
    ConstInt,
    ConstFloat,
    ConstNull,
    ConstUndef,
    ConstAggregate,
    ConstData,
    ConstExpr,
    Instruction,
    BasicBlock,
};

struct AirValue {
    ValueKind kind = ValueKind::Unknown;
    uint32_t type_id = kInvalidId;
    std::string name;
    uint64_t int_val = 0;
    uint64_t float_bits = 0;
    uint32_t addrspace = 0;
    uint32_t align = 0;
    uint32_t global_init_val = kInvalidId;
    uint32_t global_elem_type = kInvalidId;
    uint32_t func_index = kInvalidId;
    uint32_t arg_index = kInvalidId;
    uint32_t inst_index = kInvalidId;
    uint32_t bb_index = kInvalidId;
    bool is_constant_global = false;
    std::vector<uint32_t> elements;
    std::vector<uint64_t> data_elems;
    uint32_t expr_op = 0;
    uint32_t expr_subop = 0;
    uint32_t expr_type_id = kInvalidId;
    std::vector<uint32_t> expr_operands;
};

enum class InstOp : uint8_t {
    Nop = 0,
    BinOp,
    UnOp,
    Cast,
    Gep,
    Select,
    ExtractElt,
    InsertElt,
    ShuffleVec,
    Cmp,
    Ret,
    Br,
    Switch,
    Unreachable,
    Phi,
    Alloca,
    Load,
    Store,
    Call,
    ExtractVal,
    InsertVal,
    AtomicRmw,
    CmpXchg,
    Fence,
    Freeze,
};

enum AirCmpPredicate : uint32_t {
    FCmpFalse = 0,
    FCmpOeq = 1,
    FCmpOgt = 2,
    FCmpOge = 3,
    FCmpOlt = 4,
    FCmpOle = 5,
    FCmpOne = 6,
    FCmpOrd = 7,
    FCmpUno = 8,
    FCmpUeq = 9,
    FCmpUgt = 10,
    FCmpUge = 11,
    FCmpUlt = 12,
    FCmpUle = 13,
    FCmpUne = 14,
    FCmpTrue = 15,
    ICmpEq = 32,
    ICmpNe = 33,
    ICmpUgt = 34,
    ICmpUge = 35,
    ICmpUlt = 36,
    ICmpUle = 37,
    ICmpSgt = 38,
    ICmpSge = 39,
    ICmpSlt = 40,
    ICmpSle = 41,
};

enum AirConstExprOp : uint32_t {
    ConstCast = 11,
    ConstOldGep = 12,
    ConstInboundsGep = 20,
    ConstOldInrangeGep = 24,
    ConstInrangeGep = 31,
    ConstGep = 32,
};

enum class BinOpKind : uint8_t {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    SRem = 6,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
    FAdd = 20,
    FSub = 21,
    FMul = 22,
    FDiv = 23,
    FRem = 24,
};

enum class CastKind : uint8_t {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FPToUI = 3,
    FPToSI = 4,
    UIToFP = 5,
    SIToFP = 6,
    FPTrunc = 7,
    FPExt = 8,
    PtrToInt = 9,
    IntToPtr = 10,
    BitCast = 11,
    AddrSpaceCast = 12,
};

enum class AtomicOpKind : uint8_t {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Nand = 4,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
    FAdd = 11,
    FSub = 12,
    FMax = 13,
    FMin = 14,
};

// LLVM bitcode encodes acquire through seq_cst one below the in-memory AtomicOrdering values.
enum BitcodeOrdering : uint32_t {
    kAcquire = 3,
    kRelease = 4,
    kAcquireRelease = 5,
    kSequentiallyConsistent = 6,
};

struct AirInst {
    InstOp op = InstOp::Nop;
    uint32_t result_val = kInvalidId;
    uint32_t type_id = kInvalidId;
    uint32_t explicit_type_id = kInvalidId;
    uint32_t subop = 0;
    uint32_t align = 0;
    uint32_t param_attr_id = 0;
    uint32_t fast_math = 0;
    uint32_t atomic_ordering = 0;
    bool is_volatile = false;
    bool is_fcmp = false;
    bool is_inbounds = false;
    uint32_t true_bb = kInvalidId;
    uint32_t false_bb = kInvalidId;
    uint32_t switch_default_bb = kInvalidId;
    std::vector<uint32_t> operands;
    std::vector<uint32_t> indices;
    std::vector<uint64_t> switch_vals;
    std::vector<uint32_t> switch_bbs;
    std::vector<uint32_t> phi_bbs;
};

struct AirBasicBlock {
    uint32_t id = 0;
    std::vector<uint32_t> insts;
    std::vector<uint32_t> preds;
    std::vector<uint32_t> succs;
};

struct AirFunction {
    uint32_t val_id = kInvalidId;
    uint32_t func_type_id = kInvalidId;
    uint32_t param_attr_id = 0;
    std::string name;
    bool is_declaration = true;
    uint32_t module_val_base = 0;
    std::vector<uint32_t> arg_vals;
    std::vector<AirValue> local_values;
    std::vector<AirInst> insts;
    std::vector<AirBasicBlock> blocks;
};

struct AirModule;

bool is_float_type(const AirModule &mod, uint32_t ty_id);
const AirValue *get_value(const AirModule &mod, const AirFunction *fn, uint32_t id);

enum class MdKind : uint8_t {
    Null = 0,
    String,
    Tuple,
    Value,
};

struct AirMetadata {
    MdKind kind = MdKind::Null;
    std::string str;
    uint32_t value_id = kInvalidId;
    uint32_t value_type_id = kInvalidId;
    std::vector<uint32_t> operands;
};

struct AirParamAttr {
    uint32_t align = 0;
    uint32_t byval_type = kInvalidId;
    uint64_t deref_bytes = 0;
    bool is_byval = false;
    bool is_readonly = false;
    bool is_readnone = false;
    bool is_writeonly = false;
    bool is_noalias = false;
    bool is_nocapture = false;
};

struct AirParamAttrGroup {
    uint32_t group_id = 0;
    uint32_t param_index = 0;
    uint16_t workgroup_size[3] {};
    AirParamAttr attr;
};

struct AirModule {
    const uint8_t *source_bitcode = nullptr;
    size_t source_bitcode_size = 0;
    bool is_raytracing_runtime = false;
    uint32_t query_data_size = 0;
    uint32_t query_stack_size = 0;
    std::string target_triple;
    std::string data_layout;
    std::string source_filename;
    std::vector<AirType> types;
    std::vector<AirValue> values;
    std::vector<AirFunction> functions;
    std::vector<AirMetadata> metadata;
    std::unordered_map<std::string, std::vector<uint32_t>> named_metadata;
    std::unordered_map<uint32_t, uint32_t> func_const_globals;
    std::unordered_map<uint32_t, std::string> func_const_names;
    std::vector<uint32_t> required_constants;
    std::unordered_map<uint32_t, AirParamAttrGroup> param_attr_groups;
    std::vector<std::vector<uint32_t>> param_attr_lists;

    uint32_t find_function(const std::string &name) const;
    AirParamAttr get_param_attr(uint32_t param_attr_id, uint32_t param_index) const;
    uint64_t type_size_bytes(uint32_t ty_id) const;
    uint64_t function_constant_size(uint32_t ty_id) const;
    uint64_t type_align_bytes(uint32_t ty_id) const;
    uint64_t struct_field_offset(uint32_t struct_ty, uint32_t field_idx) const;
};

enum class ArgSemantic : uint8_t {
    Unknown = 0,
    Buffer,
    ResourceHandle,
    Texture,
    Sampler,
    Threadgroup,
    StageInput,
    Position,
    PatchId,
    PatchPosition,
    PatchInput,
    ComputeInput,
    PatchControlPoints,
    VertexId,
    InstanceId,
    BaseVertex,
    BaseInstance,
    ThreadPosInGrid,
    ThreadPosInThreadgroup,
    ThreadgroupPosInGrid,
    ThreadIndexInThreadgroup,
    ThreadIndexInSimdgroup,
    SimdgroupIndexInThreadgroup,
    ThreadsPerGrid,
    ThreadgroupsPerGrid,
    ThreadsPerThreadgroup,
    DispatchThreadsPerThreadgroup,
    ThreadsPerSimdgroup,
    SimdgroupsPerThreadgroup,
    FrontFacing,
    SampleId,
    SampleMask,
    PrimitiveId,
    PointCoord,
    BarycentricCoord,
    Framebuffer,
    Layer,
    ViewportIndex,
    BufferSize,
    ObjectPayload,
    Mesh,
    MeshGridProperties,
    RayOrigin,
    RayDirection,
    WorldSpaceOrigin,
    WorldSpaceDirection,
    WorldToObjectTransform,
    ObjectToWorldTransform,
    OpaquePrimitive,
    MinDistance,
    MaxDistance,
    Distance,
    GeometryId,
    GeometryTableOffset,
    InstanceTableOffset,
    UserInstanceId,
    PrimitiveData,
    Unused,
};

enum class OutSemantic : uint8_t {
    Unknown = 0,
    Position,
    PointSize,
    RenderTarget,
    Depth,
    Stencil,
    SampleMask,
    ClipDistance,
    CullDistance,
    Layer,
    ViewportIndex,
    CullPrimitive,
    AcceptIntersection,
    ContinueSearch,
    Distance,
    UserOutput,
};

enum class InterpLoc : uint8_t {
    Center = 0,
    Centroid = 1,
    Sample = 2,
};

enum class DepthQual : uint8_t {
    Any = 0,
    Greater = 1,
    Less = 2,
};

struct AirArgDesc {
    uint32_t predicate = kInvalidId;
    bool disabled = false;
    bool raster_order_group = false;
    uint32_t arg_index = 0;
    ArgSemantic semantic = ArgSemantic::Unknown;
    NVAirBindingKind binding_kind = NVAIR_BINDING_BUFFER;
    NVAirAccess access = NVAIR_ACCESS_READ;
    bool declared_read = false;
    NVAirInterpMode interp = NVAIR_INTERP_SMOOTH;
    InterpLoc interp_loc = InterpLoc::Center;
    uint32_t location_index = 0;
    uint32_t location_global_val = kInvalidId;
    bool has_location = false;
    uint32_t array_size = 1;
    uint32_t address_space = 0;
    uint32_t elem_size = 0;
    uint32_t buffer_size = 0;
    uint32_t user_loc = 0;
    uint32_t gl_binding = 0;
    bool has_gl_binding = false;
    bool has_explicit_location = false;
    uint32_t alignment = 0;
    bool is_gl_default_uniform = false;
    bool is_gl_uniform = false;
    bool is_gl_tf_buffer = false;
    bool is_interp_func = false;
    bool has_structure = false;
    bool unused = false;
    std::string name;
    std::string attr_name;
    std::string type_name;
};

struct AirOutDesc {
    uint32_t location_global_val = kInvalidId;
    uint32_t predicate = kInvalidId;
    bool disabled = false;
    bool raster_order_group = false;
    uint32_t field_index = 0;
    OutSemantic semantic = OutSemantic::Unknown;
    uint32_t index = 0;
    uint32_t blend_index = 0;
    uint32_t user_loc = 0;
    uint32_t array_size = 1;
    bool has_explicit_location = false;
    bool has_explicit_array_size = false;
    DepthQual depth_qual = DepthQual::Any;
    std::string name;
    std::string attr_name;
    std::string type_name;
};

enum class IntersectionKind : uint8_t { None, Triangle, BoundingBox, Unsupported };

struct AirEntryPoint {
    IntersectionKind intersection = IntersectionKind::None;
    bool instancing = false;
    bool triangle_data = false;
    bool world_space_data = false;
    uint32_t max_mesh_workgroups = 0;
    NVAirObjectStorage object_storage {};
    uint8_t patch_points = 0;
    bool patch_enabled = false;
    bool patch_quad = false;
    std::vector<AirArgDesc> control_point_fields;
    bool metal_instance_id = false;
    NVAirStage stage = NVAIR_STAGE_UNKNOWN;
    uint32_t func_index = kInvalidId;
    std::string name;
    uint16_t air_version[3] {0, 0, 0};
    uint16_t metal_version[3] {0, 0, 0};
    uint16_t workgroup_size[3] {1, 1, 1};
    bool has_fixed_workgroup_size = false;
    uint16_t max_threads_per_threadgroup = 0;
    uint16_t max_vertices = 0;
    uint16_t max_primitives = 0;
    uint8_t mesh_topology = 4;
    bool early_fragment_tests = false;
    std::vector<AirArgDesc> args;
    std::vector<AirOutDesc> outputs;
    std::vector<AirOutDesc> mesh_vertex_outs;
    std::vector<AirOutDesc> mesh_prim_outs;
};

struct MetallibSlice {
    NVAirMetallibEntry entry;
    const uint8_t *bitcode_ptr = nullptr;
    size_t bitcode_size = 0;
};

uint64_t hash_visible_function(
    const char *name, const uint8_t *bc, size_t bc_sz, const NVAirFunctionConstant *fconsts, uint32_t num_fconsts);
bool valid_function_constants(const NVAirFunctionConstant *constants, uint32_t count);
NVAirStatus select_library_function(
    const uint8_t *&data, size_t &size, const char *name, NVAirStage &stage, std::string &err);

NVAirStatus parse_metallib_container(const uint8_t *data,
                                     size_t size,
                                     std::vector<MetallibSlice> &out_slices,
                                     std::string &out_err);

NVAirStatus parse_llvm_bitcode(const uint8_t *data, size_t size, AirModule &out_mod, std::string &out_err);

NVAirStatus decode_air_entry_points(AirModule &mod, std::vector<AirEntryPoint> &out_entries, std::string &out_err);

NVAirStatus reflect_air_arg_buffer(const AirModule &mod,
                                   const char *entry_name,
                                   uint32_t buffer_index,
                                   std::vector<NVAirArgBufferLayout> &out_layouts,
                                   std::vector<NVAirArgBufferSlot> &out_slots);

struct CacheRecord {
    uint8_t sm = 0;
    uint8_t stage = 0;
    uint8_t num_gprs = 0;
    uint8_t num_control_barriers = 0;
    uint32_t max_warps_per_sm = 0;
    uint32_t num_instrs = 0;
    uint8_t matrix_usage = NVAIR_MATRIX_NONE;
    bool prefer_unsplit_single_warp = false;
    uint64_t num_static_cycles = 0;
    uint32_t slm_size = 0;
    uint32_t crs_size = 0;
    uint32_t smem_size = 0;
    uint16_t smem_scratch_per_thread = 0;
    uint16_t local_size[3] {0, 0, 0};
    bool writes_depth = false;
    bool z_min_bounded = false;
    bool z_max_bounded = false;
    bool early_fragment_tests = false;
    bool uses_sample_shading = false;
    bool writes_layer = false;
    bool writes_point_size = false;
    uint8_t clip_enable = 0;
    uint8_t cull_enable = 0;
    uint32_t sph[32] {};
    uint32_t gs_sph[32] {};
    bool has_gs_sph = false;
    uint8_t mesh_topology = 0;
    uint16_t mesh_max_vertices = 0;
    uint16_t mesh_max_primitives = 0;
    uint32_t task_payload_smem_size = 0;
    NVAirReflection reflection {};
    std::vector<uint8_t> code;
    std::vector<uint8_t> rodata;
    std::string asm_str;
};

class ShaderCache {
    struct Entry {
        uint8_t key[sizeof(NVAirShaderResult::cache_key)];
        CacheRecord record;
        size_t bytes;
    };
    std::mutex mutex;
    std::list<Entry> entries;
    size_t bytes = 0;

public:
    static constexpr size_t kByteBudget = 32u * 1024u * 1024u;
#ifdef DEBUG
    bool count_hits = false;
    uint64_t memory_hits = 0;
    std::atomic<uint64_t> bitcode_parses {0};
#endif
    bool load(const uint8_t *key, CacheRecord &out);
    void store(const uint8_t *key, CacheRecord &&record);
};

void populate_cache_record(const NVAirShaderResult &res, CacheRecord &out_rec);

void apply_cache_record(const CacheRecord &rec, NVAirShaderResult &out_res);

__attribute__((visibility("hidden"))) void compute_compile_cache_key(uint8_t sm,
                                                                     uint16_t chipset,
                                                                     const uint8_t *bitcode,
                                                                     size_t bitcode_size,
                                                                     const NVAirCompileOptions *opts,
                                                                     uint8_t out_key[32]);

bool cache_load_record(const char *cache_dir, const uint8_t key[32], CacheRecord &out_rec);

bool cache_store_record(const char *cache_dir, const uint8_t key[32], const CacheRecord &rec);

bool cache_serialize_record(const uint8_t key[32], const CacheRecord &rec, std::vector<uint8_t> &out_blob);

bool cache_deserialize_record(
    const void *data, size_t size, const uint8_t *expected_key, CacheRecord &out_rec, uint8_t out_key[32]);

}

#endif
