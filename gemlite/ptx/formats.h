// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

enum class Abi { Scalar, Partial, Tiled, Legacy, LegacyW64 };
enum class Reduction { None, Stream, Split };
struct Contract {
    Abi abi;
    int maps;
    int rows;
    int output_rows;
    int sb_rows;
    int output_cols = 64;  // Legacy TMA exports use a 128-byte BF16 row.
    Reduction reduction = Reduction::None;
    unsigned panel_k = 0, max_splits = 0, reduce_threads = 0;
    size_t scalar_bytes = 0;
    unsigned reduce_shared = 16384;
    // Largest integral worker ratio where a partial wave may use spare SMs.
    unsigned fractional_limit = 0;
    bool pairwise_reduction = false;
};

// Validate JSON types before narrowing to CUDA launch arguments.
unsigned launch_size(const json& value) {
    require(value.is_number_unsigned() && value <= INT32_MAX, "Invalid PTX launch size");
    return value.get<unsigned>();
}

struct ShapeDense {
    int m, n, k;

    std::string str() const {
        return std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n);
    }
    size_t hash() const {
        const uint64_t mn = (uint64_t(uint32_t(m)) << 32) | uint32_t(n);
        uint64_t h = mn * 0x9e3779b185ebca87ULL + uint64_t(k) * 0xc2b2ae3d27d4eb4fULL;
        h ^= h >> 32;
        return (h * 0x165667b19e3779f9ULL) >> 32;
    }

    bool operator==(const ShapeDense& other) const noexcept {
        return m == other.m && n == other.n && k == other.k;
    }
};

struct ShapeDenseHash {
    size_t operator()(const ShapeDense& s) const noexcept {
        return s.hash();
    }
};

// Only tiled kernels and the old W64 ABI need the large aligned packet.
struct alignas(128) Packet {
    unsigned char scalar[128];
    CUtensorMap maps[5];
};
static_assert(offsetof(Packet, maps) == 128);

CUresult replace(CUtensorMap& map, CUdeviceptr ptr) {
    return cuTensorMapReplaceAddress(&map, reinterpret_cast<void*>(ptr));
}

struct MapEncoder {
    CUtensorMap* maps;
    void operator()(int i, CUtensorMapDataType type, uint64_t width, uint64_t height,
                    uint32_t cols, uint32_t rows, CUtensorMapSwizzle swizzle) const {
        const cuuint64_t dims[] = {width, height};
        const unsigned element_bytes = type == CU_TENSOR_MAP_DATA_TYPE_UINT8 ? 1 : 2;
        const cuuint64_t strides[] = {width * element_bytes};
        const cuuint32_t box[] = {cols, rows}, steps[] = {1, 1};
        check(cuTensorMapEncodeTiled(&maps[i], type, 2, nullptr, dims, strides, box, steps,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "cuTensorMapEncodeTiled");
    }
};

struct Schedule {
    unsigned workers, reducers = 0, shift = 0;
    size_t bytes = 0;
    unsigned counters = 0;
};

Schedule schedule(const Contract& c, unsigned tiles, unsigned sms, unsigned k, unsigned bn) {
    const size_t partial = size_t(c.rows)*bn*sizeof(float);
    const unsigned steps = (k+c.panel_k-1)/c.panel_k;
    const unsigned limit = std::min({c.max_splits,steps,sms/tiles});
    if (c.reduction == Reduction::Split) {
        require(limit >= 2, "Insufficient split-K workers");
        unsigned shift = 0;
        while ((limit >> shift) >= 2) ++shift;
        const unsigned grid = tiles<<shift;
        return {grid, tiles, shift, grid*partial};
    }
    // Older Stream-K kernels use one slot per worker and require equal
    // splits. Fractional kernels index partials by worker + tile.
    const unsigned ratio = sms / tiles;
    const bool uneven = ratio && ratio <= c.fractional_limit && ratio < std::min(steps, c.max_splits);
    const unsigned grid = tiles < sms && !uneven ? tiles*limit : sms;
    require(uint64_t(tiles)*steps*grid <= UINT32_MAX, "Stream-K interval exceeds uint32");
    if (tiles % grid == 0) return {grid};
    const unsigned slots = tiles < grid ? grid + (c.fractional_limit ? tiles-1 : 0) : 2*grid;
    // With at least one tile per worker, a split tile has exactly two owners.
    // Slots 2*i+1 and 2*i+2 hold their partials. Slot zero holds the counters.
    if (c.pairwise_reduction && tiles > grid) {
        require((grid-1)*sizeof(uint32_t) <= partial, "Stream-K counters exceed the reserved slot");
        return {grid,0,0,partial*slots,grid-1};
    }
    return {grid,std::min(tiles,grid-1),0,partial*slots};
}

// Scalar entry points share one of two layouts. Tiled entry points own
// the tensor map order, descriptor templates and parameter layout.
struct ActivationLayout {
    const char *abi, *legacy_abi, *scale_dtype;
    int activation_bits, group_size, scale_row_multiple;
    bool fuse_alpha;
    unsigned scale_size = 1;
    bool per_row = false;
    size_t scale_bytes(size_t k) const {
        return (per_row ? 1 : k/group_size) * scale_size;
    }
};

// One native contract per physical layout. Several layouts can share an ABI.
struct Format : glptx_format {
    const ActivationLayout& activation;
    const char* layout;
    const char* pack;
    const char* reduce;
    int panel_k, panel_n;
    bool padded_scales, supports_n_tail;
    Contract (*validate)(const json&, const glptx_format&);
    void (*encode)(Packet&, const Contract&, const glptx_format&, ShapeDense);
    CUresult (*fill)(const glptx_plan&, const glptx_buffers&, CUdeviceptr, Packet&, bool);
    CUresult (*bind)(Packet&, const Contract&, int, CUdeviceptr, CUdeviceptr);
    int weight_rows_per_scale = 1;
};

struct ShapeActivationQuant { int m, stride, k; };

struct QuantArgs {
    CUdeviceptr x, out, scales, meta, scratch, weight;
    CUdeviceptr gamma = 0, residual = 0, updated = 0;
    float epsilon = 0;
};

struct ActivationKey {
    int m, stride, k, mode, dynamic, weight, aligned;
    bool operator==(const ActivationKey& b) const {
        return m == b.m && stride == b.stride && k == b.k && mode == b.mode &&
               dynamic == b.dynamic && weight == b.weight && aligned == b.aligned;
    }
    size_t hash() const {
        return (ShapeDenseHash{}({m,stride,k}) ^ (mode*7+dynamic*13+weight*31+aligned));
    }
    std::string str() const {
        return std::to_string(m)+"x"+std::to_string(stride)+"x"+std::to_string(k)+"x"+
               std::to_string(mode)+"x"+std::to_string(dynamic)+"x"+std::to_string(weight)+"x"+
               std::to_string(aligned);
    }
    static ActivationKey parse(const std::string& key) {
        ActivationKey r{};
        const char *p = key.data(), *end = p+key.size();
        for (int* value : {&r.m,&r.stride,&r.k,&r.mode,&r.dynamic,&r.weight,&r.aligned}) {
            auto part = std::from_chars(p, end, *value);
            require(part.ec == std::errc{} && *value >= 0, "Invalid activation autotuned_shapes key");
            p = part.ptr;
            if (p != end && *p == 'x') ++p;
        }
        require(r.str() == key && r.mode < 16 && r.dynamic <= 1 && r.weight <= r.dynamic &&
                r.aligned <= 1 && r.m > 0 && r.stride > 0 && r.k > 0,
                "Invalid activation autotuned_shapes key: " + key);
        return r;
    }
};

#include "formats/nvfp4.h"
#include "formats/mx.h"
#include "formats/fp8.h"
#include "formats/rmsnorm.h"

constexpr const char* legacy_operation = "dense_nvfp4_bf16";

const Format& dense_layout(std::string_view abi, std::string_view layout) {
    static constexpr const Format* layouts[] = {
        &nv::w64, &nv::linear, &mx::fp8, &mx::fp4, &fp8::channel, &fp8::block
    };
    for (auto* f : layouts)
        if (layout == f->layout && abi == f->abi) return *f;
    throw std::runtime_error("Unsupported PTX layout " + std::string(layout) + " for " + std::string(abi));
}

// Several dense formats may consume the same quantizer output. Select
// its adapter once at open, independently of the weight layout.
using QuantAdapter = std::variant<nv::Quant, mx::Quant, fp8::Quant, rms::Quant>;
struct QuantFactory {
    const ActivationLayout& layout;
    QuantAdapter (*make)(const json&, const json&, const DeviceInfo&);
};

template<class T>
QuantAdapter make_quant(const json& row, const json& variant, const DeviceInfo& device) {
    return T(row, variant, device);
}

template<const ActivationLayout& layout, const Format& consumer>
QuantAdapter make_norm(const json&, const json& variant, const DeviceInfo&) {
    return rms::Quant(layout, variant, consumer);
}
const QuantFactory& quant_factory(const json& row) {
    static constexpr QuantFactory factories[] = {
        {nv::activation, make_quant<nv::Quant>},
        {mx::activation8, make_quant<mx::Quant>},
        {mx::activation4, make_quant<mx::Quant>},
        {fp8::channel_quant, make_quant<fp8::Quant>},
        {fp8::block_quant, make_quant<fp8::Quant>},
        {rms::channel, make_norm<rms::channel, fp8::channel>},
        {rms::block, make_norm<rms::block, fp8::block>},
        {rms::mx8, make_norm<rms::mx8, mx::fp8>},
        {rms::mx4, make_norm<rms::mx4, mx::fp4>},
        {rms::nv4, make_norm<rms::nv4, nv::w64>},
    };
    const auto& abi = row.at("abi");
    for (const auto& f : factories)
        if (abi == f.layout.abi || (f.layout.legacy_abi && abi == f.layout.legacy_abi)) return f;
    throw std::runtime_error("Unknown activation ABI: " + abi.dump());
}
