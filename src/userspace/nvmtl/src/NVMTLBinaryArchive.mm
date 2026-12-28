//
// NVMTLBinaryArchive.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "NVMTLReflection.hpp"

#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>

typedef struct {
    uint8_t bytes[kNVMTLCacheKeyBytes];
} NVMTLArchiveHash;

static constexpr uint32_t kNVBinaryArchiveMagic = 0x4142564Eu;
static constexpr uint32_t kNVBinaryArchiveVersion = 4u;
static constexpr uint32_t kMaxArchiveNameBytes = 4096u;
static constexpr uint32_t kNamedEntry = 1u;
static constexpr unsigned kRevisionShift = 1;
// Unnamed executable entries always carry a zero revision.
static constexpr uint32_t kLinkedFunction = 1u << kRevisionShift;
static constexpr uint32_t kMetalData = 2u << kRevisionShift;
static constexpr unsigned kMaxThreadsShift = sizeof(uint16_t) * CHAR_BIT;
static constexpr uint32_t kRevisionMask = UINT16_MAX >> kRevisionShift;
static_assert(NVAIR_CODEGEN_REVISION <= kRevisionMask);

struct NVBinaryArchiveHeader {
    uint32_t magic;
    uint32_t version;
    uint8_t sm;
    uint8_t reserved[3];
    uint32_t entryCount;
};

struct NVBinaryArchiveEntry {
    uint8_t key[kNVMTLCacheKeyBytes];
    bool supportsNamedLookup;
    uint32_t dataKind;
    uint16_t maxThreads;
    std::string name;
    std::vector<uint8_t> blob;
};

static std::string keyToHexString(const uint8_t key[kNVMTLCacheKeyBytes]) {
    static const char kHex[] = "0123456789abcdef";
    constexpr unsigned digitBits = 4u;
    constexpr unsigned digitMask = (1u << digitBits) - 1u;
    std::string out(2u * kNVMTLCacheKeyBytes, '0');
    for (size_t i = 0u; i < kNVMTLCacheKeyBytes; ++i) {
        out[i * 2u] = kHex[key[i] >> digitBits];
        out[i * 2u + 1u] = kHex[key[i] & digitMask];
    }
    return out;
}

@protocol NVMTLAirEntrySPI <NSObject>
@property(nonatomic, readonly) dispatch_data_t data;
@end

@interface NVMTLDevice (Stitching)
- (nullable id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                                   destinationBinaryArchive:(NVMTLBinaryArchive *)archive
                                                      error:(NSError **)error;
@end

@implementation NVMTLBinaryArchive {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSUInteger _options;
    std::mutex _lock;
    std::unordered_map<std::string, NVBinaryArchiveEntry> _entries;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    _label = [label copy];
}
- (NSUInteger)options {
    return _options;
}

- (BOOL)loadFromData:(NSData *)data error:(NSError *_Nullable *_Nullable)error {
    if (!data || data.length < sizeof(NVBinaryArchiveHeader)) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid or truncated binary archive"}];
        }
        return NO;
    }
    const uint8_t *ptr = static_cast<const uint8_t *>(data.bytes);
    const uint8_t *end = ptr + data.length;
    NVBinaryArchiveHeader hdr {};
    memcpy(&hdr, ptr, sizeof(hdr));
    ptr += sizeof(hdr);

    if (hdr.magic != kNVBinaryArchiveMagic || hdr.version != kNVBinaryArchiveVersion) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Unsupported binary archive format"}];
        }
        return NO;
    }
    if (hdr.sm != _nvDevice.hwInfo->sm) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : [NSString
                                             stringWithFormat:@"Binary archive SM%u does not match device SM%u",
                                                              hdr.sm,
                                                              _nvDevice.hwInfo->sm]
                                     }];
        }
        return NO;
    }

    std::unordered_map<std::string, NVBinaryArchiveEntry> loaded;
    std::unordered_map<std::string_view, std::string_view> records;
    const size_t entryHeaderBytes = kNVMTLCacheKeyBytes + sizeof(uint32_t) * 3u;
    for (uint32_t i = 0u; i < hdr.entryCount; ++i) {
        if (static_cast<size_t>(end - ptr) < entryHeaderBytes) {
            if (error) {
                *error =
                    [NSError errorWithDomain:MTLBinaryArchiveDomain
                                        code:MTLBinaryArchiveErrorInvalidFile
                                    userInfo:@{NSLocalizedDescriptionKey : @"Truncated binary archive entry header"}];
            }
            return NO;
        }
        NVBinaryArchiveEntry e {};
        memcpy(e.key, ptr, sizeof(e.key));
        ptr += sizeof(e.key);
        uint32_t nameLen = 0u;
        uint32_t blobLen = 0u;
        memcpy(&nameLen, ptr, sizeof(nameLen));
        ptr += sizeof(nameLen);
        memcpy(&blobLen, ptr, sizeof(blobLen));
        ptr += sizeof(blobLen);
        uint32_t flags = 0u;
        memcpy(&flags, ptr, sizeof(flags));
        ptr += sizeof(flags);
        const bool named = (flags & kNamedEntry) != 0u;
        const uint16_t maxThreads = static_cast<uint16_t>(flags >> kMaxThreadsShift);
        const uint32_t revision = (flags >> kRevisionShift) & kRevisionMask;
        e.dataKind = named ? 0u : flags;
        if ((named && revision != NVAIR_CODEGEN_REVISION) ||
            (e.dataKind && (nameLen || (flags != kLinkedFunction && flags != kMetalData))) ||
            maxThreads > NVAIR_MAX_WORKGROUP_THREADS ||
            (maxThreads && !named) ||
            nameLen > kMaxArchiveNameBytes ||
            blobLen == 0u ||
            static_cast<size_t>(end - ptr) < static_cast<size_t>(nameLen) + static_cast<size_t>(blobLen)) {
            if (error) {
                *error =
                    [NSError errorWithDomain:MTLBinaryArchiveDomain
                                        code:MTLBinaryArchiveErrorInvalidFile
                                    userInfo:@{NSLocalizedDescriptionKey : @"Corrupt binary archive entry payload"}];
            }
            return NO;
        }
        // Compare serialized bytes before device filtering can hide conflicts.
        const size_t payloadBytes = static_cast<size_t>(nameLen) + blobLen;
        const std::string_view record(reinterpret_cast<const char *>(ptr - entryHeaderBytes),
                                      entryHeaderBytes + payloadBytes);
        auto [it, inserted] = records.try_emplace(record.substr(0, sizeof(e.key)), record);
        if (!inserted) {
            if (it->second != record) {
                if (error)
                    *error =
                        [NSError errorWithDomain:MTLBinaryArchiveDomain
                                            code:MTLBinaryArchiveErrorInvalidFile
                                        userInfo:@{NSLocalizedDescriptionKey : @"Conflicting binary archive entries"}];
                return NO;
            }
            ptr += payloadBytes;
            continue;
        }
        e.supportsNamedLookup = named;
        e.maxThreads = e.supportsNamedLookup ? maxThreads : 0u;
        e.name.assign(reinterpret_cast<const char *>(ptr), nameLen);
        ptr += nameLen;
        if (e.dataKind) {
            e.blob.assign(ptr, ptr + blobLen);
            const bool metal = e.dataKind == kMetalData;
            if (metal && blobLen > sizeof(e.key))
                memcpy(e.blob.data(), e.key, sizeof(e.key));
            uint8_t digest[kNVMTLCacheKeyBytes] {};
            nvair_sha256(e.blob.data(), e.blob.size(), digest);
            if ((metal && blobLen <= sizeof(e.key)) || memcmp(digest, metal ? ptr : e.key, sizeof(digest))) {
                if (error)
                    *error =
                        [NSError errorWithDomain:MTLBinaryArchiveDomain
                                            code:MTLBinaryArchiveErrorInvalidFile
                                        userInfo:@{NSLocalizedDescriptionKey : @"Invalid binary archive data record"}];
                return NO;
            }
            if (metal)
                memcpy(e.blob.data(), digest, sizeof(digest));
            ptr += blobLen;
            loaded.emplace(keyToHexString(e.key), std::move(e));
            continue;
        }
        NVAirShaderResult *decoded = nullptr;
        if (nvair_result_deserialize(ptr, blobLen, e.key, hdr.sm, &decoded) != NVAIR_OK) {
            if (error)
                *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                             code:MTLBinaryArchiveErrorInvalidFile
                                         userInfo:@{NSLocalizedDescriptionKey : @"Invalid binary archive shader"}];
            return NO;
        }
        const auto usage = decoded->matrix_usage;
        nvair_result_destroy(decoded);
        // Name-only lookup has no AIR key to distinguish matrix capabilities within one SM.
        if (!_nvDevice.hwInfo->matrix_k) {
            if (usage == NVAIR_MATRIX_REQUIRED) {
                ptr += blobLen;
                continue;
            }
            if (usage != NVAIR_MATRIX_NONE) {
                e.supportsNamedLookup = false;
                e.maxThreads = 0;
            }
        }
        e.blob.assign(ptr, ptr + blobLen);
        ptr += blobLen;
        loaded.emplace(keyToHexString(e.key), std::move(e));
    }

    if (ptr != end) {
        if (error)
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Unexpected binary archive data"}];
        return NO;
    }
    std::lock_guard<std::mutex> lock(_lock);
    _entries = std::move(loaded);
    return YES;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                options:(NSUInteger)options
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid binary archive descriptor"}];
        }
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _options = options;

    if (descriptor.url) {
        NSError *readErr = nil;
        NSData *fileData = [NSData dataWithContentsOfURL:descriptor.url options:0 error:&readErr];
        if (!fileData) {
            if (error) {
                *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                             code:MTLBinaryArchiveErrorInvalidFile
                                         userInfo:@{
                                             NSLocalizedDescriptionKey : readErr.localizedDescription
                                                 ?: @"Unable to read binary archive file"
                                         }];
            }
            return nil;
        }
        if (![self loadFromData:fileData error:error]) {
            return nil;
        }
    }
    return self;
}

- (BOOL)storeCompiledResult:(const NVAirShaderResult *)result
                        key:(const uint8_t[kNVMTLCacheKeyBytes])key
                       name:(nullable NSString *)name
                      error:(NSError *_Nullable *_Nullable)error {
    return [self storeCompiledResult:result key:key name:name maxThreads:0u error:error];
}

- (BOOL)storeCompiledResult:(const NVAirShaderResult *)result
                        key:(const uint8_t[kNVMTLCacheKeyBytes])key
                       name:(nullable NSString *)name
                 maxThreads:(uint16_t)maxThreads
                      error:(NSError *_Nullable *_Nullable)error {
    if (!result ||
        !key ||
        result->sm != _nvDevice.hwInfo->sm ||
        (result->matrix_usage == NVAIR_MATRIX_REQUIRED && !_nvDevice.hwInfo->matrix_k)) {
        return NO;
    }
    uint8_t *blobPtr = nullptr;
    size_t blobSize = 0u;
    if (nvair_result_serialize(result, key, &blobPtr, &blobSize) != NVAIR_OK || !blobPtr || blobSize == 0u) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorCompilationFailure
                       userInfo:@{
                           NSLocalizedDescriptionKey : @"Failed to serialize compiled shader for binary archive"
                       }];
        }
        return NO;
    }
    NVBinaryArchiveEntry entry {};
    entry.supportsNamedLookup = name != nil &&
                                !result->reflection.requires_disjoint_buffers &&
                                (result->matrix_usage == NVAIR_MATRIX_NONE || _nvDevice.hwInfo->matrix_k);
    entry.maxThreads = entry.supportsNamedLookup ? maxThreads : 0;
    memcpy(entry.key, key, sizeof(entry.key));
    entry.name = name ? name.UTF8String : "";
    entry.blob.assign(blobPtr, blobPtr + blobSize);
    nvair_free_blob(blobPtr);

    std::lock_guard<std::mutex> lock(_lock);
    _entries[keyToHexString(entry.key)] = std::move(entry);
    return YES;
}

- (BOOL)serializeToURL:(NSURL *)url options:(NSUInteger)options error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (!url) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Serialization URL must not be nil"}];
        }
        return NO;
    }

    NSMutableData *out = [[NSMutableData alloc] init];
    {
        std::lock_guard<std::mutex> lock(_lock);
        NVBinaryArchiveHeader hdr {};
        hdr.magic = kNVBinaryArchiveMagic;
        hdr.version = kNVBinaryArchiveVersion;
        hdr.sm = _nvDevice.hwInfo->sm;
        hdr.entryCount = static_cast<uint32_t>(_entries.size());
        [out appendBytes:&hdr length:sizeof(hdr)];

        for (const auto &kv : _entries) {
            const NVBinaryArchiveEntry &e = kv.second;
            const uint32_t nameLen = static_cast<uint32_t>(e.name.size());
            const uint32_t blobLen = static_cast<uint32_t>(e.blob.size());
            [out appendBytes:e.key length:sizeof(e.key)];
            [out appendBytes:&nameLen length:sizeof(nameLen)];
            [out appendBytes:&blobLen length:sizeof(blobLen)];
            uint32_t flags = e.dataKind;
            if (e.supportsNamedLookup)
                flags = kNamedEntry |
                        (NVAIR_CODEGEN_REVISION << kRevisionShift) |
                        (static_cast<uint32_t>(e.maxThreads) << kMaxThreadsShift);
            [out appendBytes:&flags length:sizeof(flags)];
            if (nameLen > 0u) {
                [out appendBytes:e.name.data() length:nameLen];
            }
            if (blobLen > 0u) {
                [out appendBytes:e.blob.data() length:blobLen];
            }
        }
    }

    NSError *writeErr = nil;
    if (![out writeToURL:url options:NSDataWritingAtomic error:&writeErr]) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : writeErr.localizedDescription
                                             ?: @"Failed to write binary archive"
                                     }];
        }
        return NO;
    }
    return YES;
}

- (BOOL)serializeToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self serializeToURL:url options:0u error:error];
}

- (NSArray<NSString *> *)keys {
    std::lock_guard<std::mutex> lock(_lock);
    NSMutableArray<NSString *> *res = [[NSMutableArray alloc] initWithCapacity:_entries.size()];
    for (const auto &kv : _entries) {
        [res addObject:[NSString stringWithUTF8String:kv.first.c_str()]];
    }
    return [res copy];
}

- (NSArray<NSString *> *)archiveFunctionIds {
    std::lock_guard<std::mutex> lock(_lock);
    NSMutableArray<NSString *> *res = [[NSMutableArray alloc] initWithCapacity:_entries.size()];
    for (const auto &kv : _entries) {
        if (!kv.second.supportsNamedLookup) {
            continue;
        }
        const std::string &n = kv.second.name.empty() ? kv.first : kv.second.name;
        [res addObject:[NSString stringWithUTF8String:n.c_str()]];
    }
    return [res copy];
}

- (NSString *)formattedDescription:(NSUInteger)indent {
    (void)indent;
    std::lock_guard<std::mutex> lock(_lock);
    return [NSString stringWithFormat:@"<NVMTLBinaryArchive: label=%@ sm=%u entries=%zu>",
                                      _label ? _label : @"",
                                      _nvDevice.hwInfo->sm,
                                      _entries.size()];
}

- (BOOL)storeComputePipelineDescriptor:(MTLComputePipelineDescriptor *)descriptor {
    return [self addComputePipelineFunctionsWithDescriptor:descriptor error:nil];
}

- (BOOL)storeRenderPipelineDescriptor:(MTLRenderPipelineDescriptor *)descriptor {
    return [self addRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
}

- (BOOL)storeMeshRenderPipelineDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor {
    return [self addMeshRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
}

- (BOOL)storeTileRenderPipelineDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor {
    return NO;
}

- (BOOL)addLibraryWithDescriptor:(MTLStitchedLibraryDescriptor *)descriptor error:(NSError **)error {
    if (!descriptor.functionGraphs.count) {
        if (error)
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorCompilationFailure
                                     userInfo:@{NSLocalizedDescriptionKey : @"Expected a stitching graph"}];
        return NO;
    }
    return [_nvDevice newLibraryWithStitchedDescriptor:descriptor destinationBinaryArchive:self error:error] != nil;
}

- (void)storeMetalData:(NSData *)data key:(const NVMTLArchiveHash *)key {
    if (!key || !data.length || data.length > UINT32_MAX - kNVMTLCacheKeyBytes)
        return;
    NVBinaryArchiveEntry entry {};
    entry.dataKind = kMetalData;
    memcpy(entry.key, key->bytes, sizeof(entry.key));
    entry.blob.resize(kNVMTLCacheKeyBytes + data.length);
    // Metal supplies the lookup key. Bind it to the serialized library before writing the digest.
    memcpy(entry.blob.data(), entry.key, sizeof(entry.key));
    memcpy(entry.blob.data() + sizeof(entry.key), data.bytes, data.length);
    uint8_t digest[kNVMTLCacheKeyBytes] {};
    nvair_sha256(entry.blob.data(), entry.blob.size(), digest);
    memcpy(entry.blob.data(), digest, sizeof(digest));
    std::lock_guard<std::mutex> lock(_lock);
    _entries[keyToHexString(entry.key)] = std::move(entry);
}

- (nullable dispatch_data_t)getArchiveDataForKey:(const NVMTLArchiveHash *)key {
    if (!key)
        return nil;
    std::lock_guard<std::mutex> lock(_lock);
    auto it = _entries.find(keyToHexString(key->bytes));
    if (it == _entries.end() || it->second.dataKind != kMetalData)
        return nil;
    const auto &blob = it->second.blob;
    return dispatch_data_create(blob.data() + kNVMTLCacheKeyBytes,
                                blob.size() - kNVMTLCacheKeyBytes,
                                nullptr,
                                DISPATCH_DATA_DESTRUCTOR_DEFAULT);
}

- (void)addArchiveEntry:(dispatch_data_t)data forKey:(const NVMTLArchiveHash *)key {
    [self storeMetalData:extractNSDataFromBitcodeObj(data) key:key];
}

- (void)addStitchedLibraryWithKey:(const NVMTLArchiveHash *)key
                      descriptors:(const void *)descriptors
                   inputFunctions:(NSArray<id<MTLFunction>> *)functions
                          library:(id<MTLLibrary>)library {
    [self storeMetalData:extractLibraryContainerData(library) key:key];
}

- (nullable id<MTLLibrary>)newStitchedLibraryWithKey:(const NVMTLArchiveHash *)key
                                         descriptors:(const void *)descriptors {
    dispatch_data_t data = [self getArchiveDataForKey:key];
    return data ? [self.device newLibraryWithData:data error:nil] : nil;
}

- (nullable id<MTLFunction>)newSpecializedFunctionWithHash:(NVMTLArchiveHash *)hash
                                               libraryPath:(nullable NSString *)path {
    dispatch_data_t data = [self getArchiveDataForKey:hash];
    if (!data)
        return nil;
    id<MTLLibrary> library = [self.device newLibraryWithData:data error:nil];
    NSArray<NSString *> *names = library.functionNames;
    return names.count == 1 ? [library newFunctionWithName:names.firstObject] : nil;
}

- (nullable dispatch_data_t)newArchiveDataForKeyInternal:(const NVMTLArchiveHash *)key {
    return [self getArchiveDataForKey:key];
}

- (void)addArchiveEntryInternal:(id<NVMTLAirEntrySPI>)entry forKey:(const NVMTLArchiveHash *)key {
    [self addArchiveEntry:entry.data forKey:key];
}

// Native pipeline results are never Apple binary cache entries.
- (nullable id)getBinaryDataForKey:(id)key {
    return nil;
}
- (nullable id)getBinaryDataForKey:(id)key reflectionType:(int8_t)reflectionType {
    return nil;
}
- (void)addBinaryEntryInternal:(id)entry forKey:(id)key {
}
- (BOOL)supportsAIRNT {
    return NO;
}
- (BOOL)remoteInsertionBegin {
    return NO;
}
- (void)remoteInsertionEnd {
}
- (nullable NSString *)getArchiveIDWithErrorInternal:(NSError *_Nullable *_Nullable)error {
    return nil;
}
- (void *)pipelineCollection {
    return nullptr;
}
- (BOOL)enumerateArchivesFromBackingFile:(id)block {
    (void)block;
    return YES;
}
- (BOOL)enumerateArchivesFromPipelineCollection:(id)block {
    (void)block;
    return YES;
}
- (BOOL)recompileToArchiveWithURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self serializeToURL:url error:error];
}

- (nullable dispatch_data_t)linkedFunctionForRecord:(NSData *)record payloadSize:(NSUInteger)size {
    if (!size || size > record.length)
        return nil;
    uint8_t key[kNVMTLCacheKeyBytes] {};
    nvair_sha256(record.bytes, record.length, key);
    std::lock_guard<std::mutex> lock(_lock);
    auto it = _entries.find(keyToHexString(key));
    if (it == _entries.end() || it->second.dataKind != kLinkedFunction)
        return nil;
    const auto &blob = it->second.blob;
    if (blob.size() != record.length || memcmp(blob.data(), record.bytes, blob.size()))
        return nil;
    return dispatch_data_create(blob.data() + (blob.size() - size), size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
}

- (void)storeLinkedFunctionRecord:(NSData *)record {
    NVBinaryArchiveEntry entry {};
    entry.dataKind = kLinkedFunction;
    nvair_sha256(record.bytes, record.length, entry.key);
    const auto *bytes = static_cast<const uint8_t *>(record.bytes);
    entry.blob.assign(bytes, bytes + record.length);
    std::lock_guard<std::mutex> lock(_lock);
    _entries[keyToHexString(entry.key)] = std::move(entry);
}

- (NVAirShaderResult *_Nullable)copyResultForKey:(const uint8_t[kNVMTLCacheKeyBytes])key {
    if (!key) {
        return nullptr;
    }
    std::vector<uint8_t> blob;
    {
        std::lock_guard<std::mutex> lock(_lock);
        auto it = _entries.find(keyToHexString(key));
        if (it == _entries.end() || it->second.dataKind) {
            return nullptr;
        }
        blob = it->second.blob;
    }
    NVAirShaderResult *res = nullptr;
    if (nvair_result_deserialize(blob.data(), blob.size(), key, _nvDevice.hwInfo->sm, &res) != NVAIR_OK) {
        return nullptr;
    }
    return res;
}

- (NVAirShaderResult *_Nullable)copyResultForName:(NSString *)name maxThreads:(uint16_t *)maxThreads {
    if (!maxThreads || !name.length) {
        return nullptr;
    }
    const std::string target = name.UTF8String;
    const uint8_t sm = _nvDevice.hwInfo->sm;
    using Result = std::unique_ptr<NVAirShaderResult, decltype(&nvair_result_destroy)>;
    auto compute = [sm](const NVBinaryArchiveEntry &entry) {
        NVAirShaderResult *raw = nullptr;
        if (!entry.supportsNamedLookup ||
            nvair_result_deserialize(entry.blob.data(), entry.blob.size(), entry.key, sm, &raw) != NVAIR_OK)
            return Result(nullptr, nvair_result_destroy);
        Result result(raw, nvair_result_destroy);
        if (result->stage != NVAIR_STAGE_COMPUTE || result->reflection.requires_disjoint_buffers)
            result.reset();
        return result;
    };
    std::lock_guard<std::mutex> lock(_lock);
    if (auto exact = _entries.find(target); exact != _entries.end()) {
        auto result = compute(exact->second);
        if (result)
            *maxThreads = exact->second.maxThreads;
        return result.release();
    }
    Result match(nullptr, nvair_result_destroy);
    uint16_t threads = 0;
    for (const auto &[key, entry] : _entries) {
        if (entry.name != target)
            continue;
        auto result = compute(entry);
        if (!result)
            continue;
        if (match)
            return nullptr;
        threads = entry.maxThreads;
        match = std::move(result);
    }
    if (match)
        *maxThreads = threads;
    return match.release();
}

@end

@implementation NVMTLPipelineLibrary {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSString *_filePath;
    BOOL _disableRunTimeCompilation;
    NVMTLBinaryArchive *_archive;
    id<MTLLibrary> _metallib;
    NSArray<NSString *> *_pipelineNames;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    _label = [label copy];
}
- (BOOL)disableRunTimeCompilation {
    return _disableRunTimeCompilation;
}
- (void)setDisableRunTimeCompilation:(BOOL)disable {
    _disableRunTimeCompilation = disable;
}
- (NSArray<NSString *> *)pipelineNames {
    return _pipelineNames ? _pipelineNames : @[];
}
- (nullable NSArray<NSString *> *)metallibPaths {
    return _filePath ? @[ _filePath ] : @[];
}
- (nullable id)pipelineCache {
    return _archive;
}
- (nullable id)functionCache {
    return _metallib;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               filePath:(NSString *)filepath
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !filepath || filepath.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                         code:MTLLibraryErrorUnsupported
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid pipeline library path"}];
        }
        return nil;
    }

    NSData *fileData = [NSData dataWithContentsOfFile:filepath options:0 error:error];
    if (!fileData || fileData.length < sizeof(uint32_t)) {
        return nil;
    }

    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _filePath = [filepath copy];

    uint32_t magic = 0u;
    memcpy(&magic, fileData.bytes, sizeof(magic));
    if (magic == kNVBinaryArchiveMagic) {
        MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
        bd.url = [NSURL fileURLWithPath:filepath];
        _archive = [[NVMTLBinaryArchive alloc] initWithDevice:device descriptor:bd options:0u error:error];
        if (!_archive) {
            return nil;
        }
        _pipelineNames = [_archive archiveFunctionIds];
        return self;
    }

    if (memcmp(fileData.bytes, "MTLB", sizeof(magic)) == 0) {
        dispatch_data_t data =
            dispatch_data_create(fileData.bytes, fileData.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        _metallib = [self.device newLibraryWithData:data error:error];
        if (!_metallib) {
            return nil;
        }
        _pipelineNames = _metallib.functionNames;
        return self;
    }

    if (error) {
        *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                     code:MTLLibraryErrorUnsupported
                                 userInfo:@{NSLocalizedDescriptionKey : @"Unrecognized pipeline library file format"}];
    }
    return nil;
}

- (nullable MTLComputePipelineDescriptor *)newComputePipelineDescriptorWithName:(NSString *)name
                                                                          error:(NSError *_Nullable *_Nullable)error {
    if (!name || !_metallib) {
        if (error) {
            *error =
                [NSError errorWithDomain:MTLLibraryErrorDomain
                                    code:MTLLibraryErrorFunctionNotFound
                                userInfo:@{NSLocalizedDescriptionKey : @"Compute pipeline descriptor unavailable"}];
        }
        return nil;
    }
    id<MTLFunction> fn = [_metallib newFunctionWithName:name];
    if (!fn) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLLibraryErrorDomain
                           code:MTLLibraryErrorFunctionNotFound
                       userInfo:@{
                           NSLocalizedDescriptionKey : [NSString stringWithFormat:@"Pipeline '%@' not found", name]
                       }];
        }
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.label = name;
    return desc;
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithName:(NSString *)name
                            options:(MTLPipelineOption)options
                         reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                              error:(NSError *_Nullable *_Nullable)error {
    if (!name) {
        return nil;
    }
    if (_archive) {
        uint16_t maxThreads = 0u;
        NVAirShaderResult *res = [_archive copyResultForName:name maxThreads:&maxThreads];
        if (res) {
            if (reflection) {
                *reflection = nil;
            }
            return static_cast<id<MTLComputePipelineState>>([[NVMTLComputePipelineState alloc] initWithDevice:_nvDevice
                                                                                            precompiledResult:res
                                                                                                      archive:_archive
                                                                                                   maxThreads:maxThreads
                                                                                                        label:name
                                                                                                        error:error]);
        }
    }
    if (_disableRunTimeCompilation) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorUnexpectedElement
                       userInfo:@{
                           NSLocalizedDescriptionKey : [NSString
                               stringWithFormat:@"Pipeline '%@' requires runtime compilation which is disabled", name]
                       }];
        }
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [self newComputePipelineDescriptorWithName:name error:error];
    if (!desc) {
        return nil;
    }
    return [_nvDevice newComputePipelineStateWithDescriptor:desc options:options reflection:reflection error:error];
}

- (nullable MTLRenderPipelineDescriptor *)newRenderPipelineDescriptorWithName:(NSString *)name
                                                                        error:(NSError *_Nullable *_Nullable)error {
    (void)name;
    if (error) {
        *error =
            [NSError errorWithDomain:MTLLibraryErrorDomain
                                code:MTLLibraryErrorFunctionNotFound
                            userInfo:@{NSLocalizedDescriptionKey : @"Render pipeline descriptor not found in library"}];
    }
    return nil;
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithName:(NSString *)name
                           options:(MTLPipelineOption)options
                        reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                             error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (reflection) {
        *reflection = nil;
    }
    if (error) {
        *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                     code:MTLLibraryErrorFunctionNotFound
                                 userInfo:@{
                                     NSLocalizedDescriptionKey : [NSString
                                         stringWithFormat:@"Render pipeline '%@' not found", name ? name : @""]
                                 }];
    }
    return nil;
}

@end
