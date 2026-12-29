// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

namespace mx {
// MX kernels consume 32 packed bytes at a time. Each vector carries
// one E8M0 scale for E4M3 or a pair of adjacent scales for packed E2M1.
constexpr auto layout8 = "gemlite_mxfp8_w64_k32";
constexpr auto layout4 = "gemlite_mxfp4_w64_k64";

Contract validate(const json& h, const glptx_format& format) {
    const auto& cfg = h.at("constexpr");
    const auto& spec = h.at("launch");
    const auto& rule = h.at("constraints");
    const auto tile = rule.at("mnk_multiple").get<std::array<int, 3>>();
    const int bm = tile[0], bn = tile[1];
    const auto& maps = spec.at("tensor_maps");
    const int panels = spec.value("panels_per_stage", 1);
    const bool tail = spec.value("compact_tail", false);
    const auto scheduler = spec.value("scheduler", "");
    const bool stream = scheduler == "stream_k", split = scheduler == "split_k";
    const int elements_per_byte = 8 / format.weight_bits;
    require(spec.at("abi") == format.abi &&
            cfg.at("group_size") == format.group_size && cfg.at("W_nbits") == format.weight_bits &&
            cfg.at("elements_per_sample") == elements_per_byte && cfg.at("meta_dtype") == format.scale_dtype &&
            cfg.at("output_dtype") == format.output_dtype && cfg.at("acc_dtype") == format.acc_dtype &&
            cfg.at("BLOCK_SIZE_M") == bm && cfg.at("BLOCK_SIZE_N") == bn &&
            maps.is_array() && cfg.at("use_tma") == !maps.empty(), "Invalid MX layout");
    require((scheduler.empty() || scheduler == "grid_stride" || stream || split) &&
            spec.value("persistent", false) == (scheduler == "grid_stride" || stream) &&
            (panels == 1 || panels == 2) && (!tail || panels == 2) &&
            (panels == 1 || tail || tile[2] % (128 * elements_per_byte) == 0), "Invalid MX launch geometry");

    Contract c{maps.empty() ? Abi::Scalar : Abi::Tiled, int(maps.size()), bm, 0, maps.empty() ? 0 : bn, 32};
    json args = json::array();
    auto arg = [&](const char* name, const std::string& type) { args.push_back(json::array({name,type})); };
    if (maps.empty()) {
        require(!split && !stream && panels == 1, "Expected a tiled reduction");
        for (auto name : {"a","b","c","sa","sb"}) arg(name,"ptr");
    } else {
        require(bm <= 256 && bn <= 256 && cfg.at("BLOCK_SIZE_K") == 64*panels*elements_per_byte &&
                maps.size() == size_t(3 + panels) &&
                (panels == 1 || spec.at("activation_map_rank") == 2), "Invalid MX map count");
        const auto& out = maps.at(3);
        require(out.is_array() && out.size() == 4 && out.at(2).is_number_integer() &&
                out.at(2) > 0 && out.at(2) <= bm, "Invalid MX output box");
        c.output_rows = out.at(2);
        json boxes = {{"a",64*panels,bm,64*panels},{"sa",128,2*panels,0},{"sb",bn,2*panels,0},
                      {"c",32,c.output_rows,64}};
        if (panels == 2) boxes.push_back({"b",128,bn/2,0});
        require(maps == boxes, "Invalid MX tensor maps");
        arg("b","ptr");
        if (stream) arg("workers","u64");
        c.panel_k = panels * 64 * elements_per_byte;
        if (stream || split) {
            arg("scratch","ptr");
            c.reduction = split ? Reduction::Split : Reduction::Stream;
            // Original MX artifacts omit some fields of the reducer ABI.
            c.max_splits = launch_size(spec.value("max_splits", json(8u)));
            c.reduce_threads = launch_size(spec.value("reduce_threads", json(256u)));
            c.reduce_shared = launch_size(spec.value("reduce_shared_bytes", json(16384u)));
            c.fractional_limit = stream && spec.value("fractional_workers", false) ? 1u : 0u;
            require(spec.at("partial_tile_bytes") == bm*bn*4 && c.reduce_shared &&
                    spec.value("panel_k", c.panel_k) == c.panel_k,
                    "Invalid MX reduction");
        }
    }
    for (auto name : {"m","n","k"}) arg(name,"i32");
    if (split) arg("split_shift","u32");
    if (c.maps) arg("maps","tensormap[" + std::to_string(c.maps) + "]");
    require(spec.at("params") == args, "Unexpected MX parameters");
    return c;
}

// A is always row-major, including a compact final 32-byte group. Its 2D
// box spans the entire stage. Only panel-major B needs a third dimension.
void encode_maps(Packet& buf, const Contract& c, const glptx_format& format, ShapeDense shape) {
    const auto [m,n,width] = shape;
    const int elements_per_byte = 8 / format.weight_bits;
    const int k = width / elements_per_byte;
    const auto scale = elements_per_byte == 1 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_UINT16;
    MapEncoder encode{buf.maps};
    constexpr auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    constexpr auto none = CU_TENSOR_MAP_SWIZZLE_NONE;
    constexpr auto sw64 = CU_TENSOR_MAP_SWIZZLE_64B;
    const bool paired = c.maps == 5;
    encode(0, u8, k, m, paired ? 128 : 64, c.rows, paired ? CU_TENSOR_MAP_SWIZZLE_128B : sw64);
    if (paired && k >= 128) {
        const cuuint64_t dims[] = {128, unsigned(n/2), unsigned(k/64)};
        const cuuint64_t strides[] = {128, 64ull*n};
        const cuuint32_t box[] = {128, unsigned(c.sb_rows/2), 2}, steps[] = {1,1,1};
        check(cuTensorMapEncodeTiled(&buf.maps[4], u8, 3, nullptr, dims, strides, box, steps,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, none,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
              "MX weight panel map");
    }
    encode(1, scale, (m+127)/128*128, k/32, 128, paired ? 4 : 2, none);
    encode(2, scale, n, k/32, c.sb_rows, paired ? 4 : 2, none);
    encode(3, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, m, c.output_cols, c.output_rows, sw64);
}

struct Tiled { CUdeviceptr b; int m,n,k; };
struct Split { CUdeviceptr b, scratch; int m,n,k; unsigned shift; };
struct Stream { CUdeviceptr b; uint64_t workers; CUdeviceptr scratch; int m,n,k; };

CUresult bind(Packet& buf, const Contract& cfg, int k, CUdeviceptr b, CUdeviceptr sb) {
    CUresult rc = replace(buf.maps[2], sb);
    if (rc != CUDA_SUCCESS || cfg.maps < 5 || unsigned(k) < cfg.panel_k) return rc;
    return replace(buf.maps[4], b);
}

template<class Plan>
CUresult fill(const Plan& p, const glptx_buffers& b, CUdeviceptr scratch,
              Packet& buf, bool fixed_weights) {
    const auto& cfg = p.contract;
    const auto s = p.shape;
    std::memcpy(&buf, &p.maps->initial, p.bytes);
    auto put = [&](auto args) { std::memcpy(buf.scalar, &args, sizeof(args)); };
    if (cfg.reduction == Reduction::Stream)
        put(Stream{b.b,p.launch.grid,scratch,s.m,s.n,s.k});
    else if (cfg.reduction == Reduction::Split)
        put(Split{b.b,scratch,s.m,s.n,s.k,p.split_shift});
    else
        put(Tiled{b.b,s.m,s.n,s.k});
    CUresult rc;
    if ((rc=replace(buf.maps[0], b.a))) return rc;
    if ((rc=replace(buf.maps[1], b.a_scales))) return rc;
    if (!fixed_weights && (rc=bind(buf, cfg, s.k, b.b, b.b_scales))) return rc;
    return replace(buf.maps[3], b.c);
}

constexpr ActivationLayout activation8{
    "activation_mxfp8_v2", "activation_mxfp8_v1", "ue8m0", 8, 32, 128, false
};
constexpr ActivationLayout activation4{
    "activation_mxfp4_v2", "activation_mxfp4_v1", "ue8m0", 4, 32, 128, false
};

constexpr Format dense(const ActivationLayout& a, const char* abi, const char* layout, const char* pack) {
    const int elements_per_byte = 8 / a.activation_bits;
    return {
        {abi, a.scale_dtype, "bf16", "fp32", a.activation_bits, a.activation_bits, a.group_size,
         false, 32*elements_per_byte, a.scale_row_multiple},
        a, layout, pack, "mx_reduce", 64*elements_per_byte, 64, true, true,
        validate, encode_maps, fill<glptx_plan>, bind
    };
}
constexpr auto fp8 = dense(activation8, "dense_mxfp8_v1", layout8, "gemlite_pack_mxfp8");
constexpr auto fp4 = dense(activation4, "dense_mxfp4_v1", layout4, "gemlite_pack_mxfp4");

struct Quant {
    CUfunction pack = nullptr, padded_pack = nullptr;
    std::array<CUfunction,5> transforms{};
    unsigned rows, cols, threads, elements_per_byte, decode_rows;
    bool reverse, padded_input, specialized, extended_input, decode_silu_mul, decode_gelu_mul;

    Quant(const json& row, const json& v, const DeviceInfo&)
        : threads(launch_size(v.at("threads"))), elements_per_byte(row.at("abi") == activation4.abi || row.at("abi") == activation4.legacy_abi ? 2 : 1),
          decode_rows(v.value("decode_rows",0u)), reverse(v.value("reverse_grid",false)),
          padded_input(row.at("abi") != activation8.legacy_abi),
          specialized(row.value("specialized_transforms",false)),
          extended_input(specialized || row.at("abi") == activation4.abi),
          decode_silu_mul(v.value("decode_silu_mul",false)),
          decode_gelu_mul(v.value("decode_gelu_mul",false)) {

        const auto tile = v.at("tile").get<std::array<unsigned,2>>();
        rows = tile[0];
        cols = tile[1];
        // A flat CTA covers one live row and fills unused positions in the first
        // 128-row scale block. Each live scale group starts at an eight-element offset.
        require(!decode_rows || (rows == 1 && decode_rows <= 16 && !reverse),
                "Invalid MX decode tile");
        require(threads &&
                rows && rows <= 128 && 128 % rows == 0 && cols && cols % 32 == 0 &&
                uint64_t(rows)*cols == 8*threads, "Invalid MX quantization tile");
    }
    bool supports_grid(int m, int k, unsigned max_y) const {
        if (decode_rows) return unsigned(m) <= decode_rows;
        return (reverse ? (k+cols-1)/cols : ((unsigned(m)+127)/128*128)/rows) <= max_y;
    }
    bool supports(const ActivationKey& s) const {
        const bool gated = (s.mode & 7) >= 5;
        if (gated && (s.stride & 1)) return false;
        const int width = gated ? s.stride / 2 : s.stride;
        if (decode_rows) {
            // The flat tile reads full BF16 vectors from either X or [gate | up].
            constexpr int silu_and_mul = 5, gelu_and_mul = 6, gelu_tanh_and_mul = 7;
            const bool ok_mode = s.mode == 0 ||
                (decode_silu_mul && s.mode == silu_and_mul) ||
                (decode_gelu_mul && (s.mode == gelu_and_mul || s.mode == gelu_tanh_and_mul));
            if (!s.aligned || width != s.k || s.k > INT32_MAX/4 || !ok_mode)
                return false;
        }
        return s.k % (32 * elements_per_byte) == 0 && width <= s.k && (width == s.k || padded_input) &&
               (extended_input || (s.mode == 0 && s.aligned)) && !s.dynamic && !s.weight &&
               int64_t(s.m)*std::max(s.k,s.stride) <= INT32_MAX;
    }
    bool valid(const ActivationKey&, const QuantArgs& a) const {
        return !(a.x & 1) && !a.meta && !((a.out | a.scales) & 15);
    }
    bool can_fuse(ShapeActivationQuant, int, CUdeviceptr, CUdeviceptr) const { return false; }
    size_t output_bytes(size_t k) const { return k/elements_per_byte + k/32; }
    template<class Load>
    void load_functions(Load get) {
        auto load = [&](const char* name, int pointers, int dims) {
            return get(name, pointers, dims, threads, 0);
        };
        pack = load("qact",3,2);
        if (decode_rows) {
            if (decode_silu_mul) transforms[1] = load("qact_silu",3,4);
            if (decode_gelu_mul) {
                transforms[2] = load("qact_gelu",3,4);
                transforms[3] = load("qact_gelu_tanh",3,4);
            }
            return;
        }
        if (padded_input) padded_pack = load("qact_padded",3,3);
        if (specialized) {
            transforms = {load("qact_fp16",3,4), load("qact_silu",3,4), load("qact_gelu",3,4),
                          load("qact_gelu_tanh",3,4), load("qact_relu2",3,4)};
        } else if (extended_input) {
            transforms.fill(load("qact_transform",3,4));
        }
    }
    CUresult run(const ActivationKey& key, QuantArgs a, CUstream stream) const {
        int m=key.m, k=key.k, stride=key.stride;
        unsigned gx = (k+cols-1)/cols, gy = ((unsigned(m)+127)/128*128)/rows;
        if (decode_rows) gy = m;
        if (reverse) std::swap(gx,gy);
        int mode = key.mode;
        void* args[] = {&a.x,&a.out,&a.scales,&m,&k,&stride,&mode};
        const bool aligned = stride == k && key.aligned;
        const int op = mode & 7;
        const auto fn = mode ? transforms[op > 4 ? op - 4 : op] : (aligned ? pack : padded_pack);
        return cuLaunchKernel(fn,gx,gy,1,threads,1,1,0,stream,args,nullptr);
    }
};
} // namespace mx
