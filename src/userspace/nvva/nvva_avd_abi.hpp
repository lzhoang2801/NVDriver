//
// nvva_avd_abi.hpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvva_avd_abi_hpp
#define nvva_avd_abi_hpp

#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurface.h>
#include <stddef.h>
#include <stdint.h>

namespace nvva::avd {

struct Table;
class Driver;

template <typename T> struct List {
    uint32_t count;
    T *items;
};

struct Input {
    uint32_t index;
    const io_service_t *services;
    uint32_t mask;
    uint64_t reserved[2];
};

struct Function {
    uint32_t kind;
    uint64_t selector;
    uint32_t engine;
};

struct Format {
    uint32_t code, layout;
};

struct FunctionCaps {
    Function function;
    uint64_t limits[2];
    uint32_t inputCount;
    Format inputs[64];
    uint32_t outputCount;
    Format outputs[64];
    const FunctionCaps *next;
};

struct Engine {
    uint32_t id;
    char name[64];
};

struct Capabilities {
    List<const Engine *> engines;
    List<const FunctionCaps *> functions;
};

struct Reply {
    uint32_t renderer, flags;
    const Capabilities *caps;
    uint32_t version[3];
    char name[16];
    uint8_t reserved[0xfc];
};

struct DriverCreate {
    uint32_t index;
    const Table *table;
};

struct FunctionRequest {
    uint32_t kind, pad04;
    uint64_t selector;
    uint32_t engine, pad14[3];
    uint32_t width, height;
    Format input;
    uint32_t pixelFormat, outputLayout;
    const FunctionRequest *next;
};

struct Contexts {
    List<const Function *> functions;
    void **handles;
};

struct ContextInit {
    const Contexts *contexts;
    const Capabilities *caps;
};

struct Request {
    uint32_t kind, selector, engine, output;
};

struct StreamInfo {
    Request request;
    uint32_t size;
    Format format;
    uint32_t alignment, granularity, padding[4];
};

struct StreamPool {
    uint32_t pool, reserved, size;
    Format format;
    uint32_t count;
    uint8_t **buffers;
};

struct Geometry {
    uint32_t *width, *height, *pitch, *alignment;
};

struct PixelInfo {
    Request request;
    uint32_t width, height;
    Format format;
    uint32_t planes, capacity;
    Geometry geometry;
};

struct Pixel {
    Format format;
    uint32_t planes;
    Geometry geometry;
    void **addresses;
};

struct PixelPool {
    uint32_t pool, reserved, width, height, count;
    Pixel *records;
};

struct Slice {
    uint32_t length, offset, bitOffset;
};

struct Picture {
    uint32_t pool, index;
    uint64_t secondary;
    uint32_t field;
    int32_t top, bottom;
    uint32_t reserved;
    uint8_t previous[16][0x40];
    const uint32_t *sps, *pps;
    uint32_t streamPool, streamIndex, count;
    const void *metadata;
    const uint32_t *const *headers;
    const Slice *const *slices;
};

struct HevcRef {
    uint32_t slot;
    int32_t poc;
    uint32_t marking, pad;
    IOSurfaceRef surface;
};

struct HevcSlice {
    const uint8_t *nal;
    uint32_t zero08, pad0c;
    uint64_t nalOffset;
    uint32_t nalLength, headerSize;
    const void *header;
    HevcRef l0[16], l1[16];
};

struct HevcPicture {
    uint32_t slot;
    int32_t poc;
    uint32_t unknown08, pad0c;
    IOSurfaceRef surface;
    const uint8_t *sps, *pps;
    uint32_t sliceCount, pad2c;
    const HevcSlice *slices;
    uint8_t passthrough[0x40];
};

struct Vp9Picture {
    const uint8_t *frame;
    uint32_t frameSize, pad0c;
    uint8_t hdr[0x1240];
    IOSurfaceRef surface;
    uint8_t pad1258[8];
    uint8_t refs[8][0x1258];
    int32_t refIdx[3];
    uint32_t pad0a52c;
    uint32_t tileCount, pad0a534;
    const void *tiles;
    uint8_t tilesPresent, pad0a541[7];
};

struct Output {
    uint32_t width, height, pool, index;
    IOSurfaceRef surface;
};

struct Transfer {
    IOSurfaceRef source, destination;
    uint32_t seed[3], enabled[3];
    const int8_t *noise[3];
    uint32_t scaled, scale, shift;
};

struct AvcEncodePayload {
    uint32_t pool, index, capacity, read, write, reserved;
    const void *picture;
    IOSurfaceRef surface;
    uint32_t flags, recon;
    uint8_t references[16][0x2c];
    const uint32_t *sps, *pps;
    uint64_t reserved300;
    uint32_t slices, reserved30c;
    const uint32_t *nal;
    const uint32_t *const *slice;
    const uint32_t *headers, *controls;
    uint32_t *stats;
};

struct HevcEncodePayload {
    uint32_t slot;
    int32_t poc;
    uint32_t marking, pad0c;
    IOSurfaceRef surface;
    HevcRef l0[16], l1[16];
    const void *vps, *sps, *pps, *parameters;
    uint32_t forbidden, nal, layer, temporalPlusOne, temporal, slices;
    const uint32_t *slice;
    uint8_t reserved358[0x28];
    uint32_t reconSlot;
    int32_t reconPoc;
    uint32_t reconMarking, pad38c;
    IOSurfaceRef recon;
    uint32_t pool, index;
    uint64_t read, write;
    const uint32_t *controls;
    uint32_t *stats;
    uint64_t reserved3c0;
};

static_assert(sizeof(AvcEncodePayload) == 0x338 &&
              offsetof(AvcEncodePayload, surface) == 0x20 &&
              offsetof(AvcEncodePayload, sps) == 0x2f0 &&
              offsetof(AvcEncodePayload, nal) == 0x310 &&
              offsetof(AvcEncodePayload, stats) == 0x330);
static_assert(sizeof(HevcEncodePayload) == 0x3c8 &&
              offsetof(HevcEncodePayload, surface) == 0x10 &&
              offsetof(HevcEncodePayload, l1) == 0x198 &&
              offsetof(HevcEncodePayload, vps) == 0x318 &&
              offsetof(HevcEncodePayload, nal) == 0x33c &&
              offsetof(HevcEncodePayload, slice) == 0x350 &&
              offsetof(HevcEncodePayload, recon) == 0x390 &&
              offsetof(HevcEncodePayload, pool) == 0x398 &&
              offsetof(HevcEncodePayload, read) == 0x3a0 &&
              offsetof(HevcEncodePayload, write) == 0x3a8 &&
              offsetof(HevcEncodePayload, controls) == 0x3b0 &&
              offsetof(HevcEncodePayload, stats) == 0x3b8);

struct Command {
    Function function;
    void *context;
    const void *payload;
    const Command *dependency, *next;
};

struct Query {
    uint64_t token;
    uint32_t engine, wait, status, detail;
};

struct Parameter {
    uint32_t key;
    const void *value;
};

struct ContextParam {
    Function function;
    void *context;
    uint32_t key;
    const void *value;
};

struct Table {
    void *owner;
    int (*create)(Driver **, const DriverCreate *);
    int (*destroy)(Driver *);
    int (*createContexts)(Driver *, ContextInit *);
    int (*deleteContexts)(Driver *, const List<void *> *);
    int (*streamInfo)(Driver *, StreamInfo *);
    int (*allocateStream)(Driver *, StreamPool *);
    int (*freeStream)(Driver *, uint32_t);
    int (*pixelInfo)(Driver *, PixelInfo *);
    int (*allocatePixels)(Driver *, PixelPool *);
    int (*freePixels)(Driver *, uint32_t);
    int (*schedule)(Driver *, const List<const Command *> *, List<uint64_t> *);
    int (*query)(Driver *, List<Query> *);
    int (*setContext)(Driver *, void *);
    int (*getContext)(Driver *, void *);
    int (*setDriver)(Driver *, const List<Parameter> *);
    int (*getDriver)(Driver *, List<Parameter> *);
};

static_assert(sizeof(Input) == 0x28 && offsetof(Input, mask) == 0x10);
static_assert(sizeof(Reply) == 0x128 && offsetof(Reply, name) == 0x1c);
static_assert(sizeof(Table) == 0x88 && offsetof(Table, schedule) == 0x58);
static_assert(sizeof(FunctionCaps) == 0x438 &&
              offsetof(FunctionCaps, inputs) == 0x2c &&
              offsetof(FunctionCaps, outputs) == 0x230 &&
              offsetof(FunctionCaps, next) == 0x430);
static_assert(offsetof(StreamInfo, alignment) == 0x1c && offsetof(StreamPool, buffers) == 0x18);
static_assert(offsetof(PixelInfo, geometry) == 0x28 && sizeof(Pixel) == 0x38 && offsetof(PixelPool, records) == 0x18);
static_assert(offsetof(Transfer, enabled) == 0x1c &&
              offsetof(Transfer, noise) == 0x28 &&
              offsetof(Transfer, shift) == 0x48 &&
              sizeof(Transfer) == 0x50);
static_assert(sizeof(Query) == 0x18 && offsetof(Query, status) == 0x10);
static_assert(offsetof(Command, payload) == 0x20 && offsetof(Command, next) == 0x30);
static_assert(offsetof(Picture, sps) == 0x420 && offsetof(Picture, slices) == 0x450);
static_assert(offsetof(Vp9Picture, hdr) == 0x10 &&
              offsetof(Vp9Picture, surface) == 0x1250 &&
              offsetof(Vp9Picture, refs) == 0x1260 &&
              offsetof(Vp9Picture, refIdx) == 0xa520 &&
              offsetof(Vp9Picture, tileCount) == 0xa530 &&
              offsetof(Vp9Picture, tiles) == 0xa538 &&
              offsetof(Vp9Picture, tilesPresent) == 0xa540 &&
              sizeof(Vp9Picture) == 0xa548);
static_assert(offsetof(Output, surface) == 0x10 && sizeof(Query) == 0x18);
static_assert(sizeof(ContextParam) == 0x30 && offsetof(ContextParam, key) == 0x20);
static_assert(sizeof(FunctionRequest) == 0x40 &&
              offsetof(FunctionRequest, width) == 0x20 &&
              offsetof(FunctionRequest, pixelFormat) == 0x30 &&
              offsetof(FunctionRequest, next) == 0x38);
static_assert(sizeof(HevcRef) == 24 &&
              sizeof(HevcSlice) == 0x328 &&
              offsetof(HevcSlice, nalOffset) == 0x10 &&
              offsetof(HevcSlice, header) == 0x20 &&
              offsetof(HevcSlice, l0) == 0x28 &&
              offsetof(HevcSlice, l1) == 0x1a8);
static_assert(offsetof(HevcPicture, surface) == 0x10 &&
              offsetof(HevcPicture, sps) == 0x18 &&
              offsetof(HevcPicture, sliceCount) == 0x28 &&
              offsetof(HevcPicture, slices) == 0x30 &&
              sizeof(HevcPicture) == 0x78);

}

extern "C" __attribute__((visibility("default"))) int AVD_CreateAVDAccelerator(nvva::avd::Table **out,
                                                                               const nvva::avd::Input *input,
                                                                               nvva::avd::Reply *reply);
extern "C" __attribute__((visibility("default"))) int AVD_DestroyAVDAccelerator(nvva::avd::Table *table);

#endif
