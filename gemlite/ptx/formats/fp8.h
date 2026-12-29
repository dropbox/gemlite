// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

namespace fp8 {
// E4M3 inputs are row-major. Channel scales broadcast over K. Block scales
// advance every 128 K values, with one weight scale per 128 output channels.
constexpr ActivationLayout channel_quant{"activation_fp8_channel_v1", nullptr, "fp32", 8, 1, 1, false, sizeof(float), true};
constexpr ActivationLayout block_quant{"activation_fp8_block_v1", nullptr, "fp32", 8, 128, 1, false, sizeof(float)};

struct PartialArgs {
    CUdeviceptr a,b,c,sa,sb,scratch;
    int m,n,k;
    unsigned split_shift_or_workers;
};
static_assert(sizeof(PartialArgs) == 64);

Contract validate(const json& h, const glptx_format& f) {
    const auto& cfg = h.at("constexpr");
    const auto& launch = h.at("launch");
    const auto tile = h.at("constraints").at("mnk_multiple").get<std::array<int,3>>();
    json params = json::array({{"a","ptr"},{"b","ptr"},{"c","ptr"},{"sa","ptr"},{"sb","ptr"},
                         {"m","i32"},{"n","i32"},{"k","i32"}});
    const auto& maps = launch.at("tensor_maps");
    const bool tiled = cfg.at("use_tma");
    const auto scheduler = launch.value("scheduler", "");
    const bool split = scheduler == "split_k", stream = scheduler == "stream_k";
    require((scheduler.empty() || scheduler == "grid_stride" || split || stream) &&
            launch.value("persistent", false) == (stream || scheduler == "grid_stride"),
            "Invalid FP8 scheduler");
    if (split || stream) {
        params.insert(params.begin() + 5, json::array({"scratch","ptr"}));
        params.push_back({stream ? "workers" : "shift","i32"});
    }
    if (tiled) params.push_back({"maps","tensormap[3]"});
    require(launch.at("abi") == f.abi && launch.at("params") == params &&
            maps.is_array() && (tiled || (maps.empty() && !launch.value("persistent",false))) &&
            cfg.at("W_nbits") == f.weight_bits && cfg.at("group_size") == f.group_size &&
            cfg.at("elements_per_sample") == 1 && cfg.at("meta_dtype") == f.scale_dtype &&
            cfg.at("output_dtype") == f.output_dtype && cfg.at("acc_dtype") == f.acc_dtype &&
            cfg.at("BLOCK_SIZE_M") == tile[0] && cfg.at("BLOCK_SIZE_N") == tile[1] &&
            tile[2] % f.k_alignment == 0, "Invalid FP8 launch contract");
    Contract c{tiled ? Abi::Tiled : (split ? Abi::Partial : Abi::Scalar),
               tiled ? 3 : 0, tile[0], 0, (tiled || split) ? tile[1] : 0, 32};
    if (split || stream) {
        c.reduction = split ? Reduction::Split : Reduction::Stream;
        c.scalar_bytes = sizeof(PartialArgs);
        c.panel_k = cfg.at("BLOCK_SIZE_K");
        c.max_splits = launch_size(launch.at("max_splits"));
        c.reduce_threads = launch_size(launch.at("reduce_threads"));
        c.reduce_shared = launch_size(launch.at("reduce_shared_bytes"));
        require(tiled == stream && c.panel_k == unsigned(tile[2]), "Invalid FP8 reduction panel");
        if (stream) {
            require(launch.at("fractional_workers") == true &&
                    launch.at("partial_tile_bytes") == uint64_t(tile[0])*tile[1]*sizeof(float),
                    "Invalid FP8 Stream-K scratch layout");
            c.fractional_limit = c.max_splits;
        }
    }
    if (!tiled) return c;
    require(maps.size() == 3 && maps.at(2).size() == 4 &&
            maps.at(2).at(2).is_number_integer(), "Invalid FP8 output map");
    const int output_rows = maps.at(2).at(2);
    const int width = cfg.at("BLOCK_SIZE_K");
    const json expected = {{"a",width,tile[0],width},{"b",width,tile[1],width},{"c",32,output_rows,64}};
    require(maps == expected && output_rows > 0 && output_rows <= tile[0] && tile[0] <= 256 && tile[1] <= 256 &&
            (width == 64 || width == 128), "Invalid FP8 TMA descriptors");
    c.output_rows = output_rows;
    c.panel_k = width;
    return c;
}

void encode(Packet& buf, const Contract& cfg, const glptx_format&, ShapeDense s) {
    MapEncoder map{buf.maps};
    constexpr auto sw = CU_TENSOR_MAP_SWIZZLE_64B;
    const auto input_swizzle = cfg.panel_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : sw;
    map(0, CU_TENSOR_MAP_DATA_TYPE_UINT8, s.k, s.m, cfg.panel_k, cfg.rows, input_swizzle);
    map(1, CU_TENSOR_MAP_DATA_TYPE_UINT8, s.k, s.n, cfg.panel_k, cfg.sb_rows, input_swizzle);
    map(2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, s.n, s.m, cfg.output_cols, cfg.output_rows, sw);
}

CUresult bind(Packet& buf, const Contract&, int, CUdeviceptr b, CUdeviceptr) {
    return replace(buf.maps[1], b);
}

template<class Plan>
CUresult fill(const Plan& p, const glptx_buffers& b, CUdeviceptr scratch, Packet& buf, bool fixed) {
    const auto s = p.shape;
    if (p.contract.maps) std::memcpy(&buf, &p.maps->initial, p.bytes);
    if (p.contract.reduction != Reduction::None) {
        unsigned workers = p.contract.reduction == Reduction::Stream ? p.launch.grid : p.split_shift;
        PartialArgs args{b.a,b.b,b.c,b.a_scales,b.b_scales,scratch,s.m,s.n,s.k,workers};
        std::memcpy(buf.scalar, &args, sizeof(args));
        if (!p.contract.maps) return CUDA_SUCCESS;
    } else {
        struct Args { CUdeviceptr a,b,c,sa,sb; int m,n,k; };
        Args args{b.a,b.b,b.c,b.a_scales,b.b_scales,s.m,s.n,s.k};
        std::memcpy(buf.scalar, &args, sizeof(args));
    }
    CUresult rc = replace(buf.maps[0], b.a);
    if (rc == CUDA_SUCCESS && !fixed) rc = bind(buf,p.contract,s.k,b.b,b.b_scales);
    return rc == CUDA_SUCCESS ? replace(buf.maps[2], b.c) : rc;
}

constexpr Format dense(const ActivationLayout& q, const char* abi, const char* layout, int alignment, int n_group) {
    return {
        {abi,q.scale_dtype,"bf16","fp32",8,8,q.group_size,false,alignment,1},
        q, layout, nullptr, "fp8_reduce", alignment, 64, false, true,
        validate, encode, fill<glptx_plan>, bind, n_group
    };
}
constexpr auto channel = dense(channel_quant,"dense_fp8_channel_v1","gemlite_fp8_channel",32,1);
constexpr auto block = dense(block_quant,"dense_fp8_block_v1","gemlite_fp8_block",128,128);

struct Quant {
    const ActivationLayout& layout;
    unsigned threads, shared, rows, cols, max_k;
    bool vector;
    unsigned stride_multiple, ctas_per_row, max_m;
    unsigned mask = 0;
    std::array<CUfunction,16> functions{};

    Quant(const json& row, const json& v, const DeviceInfo&)
        : layout(row.at("abi") == channel_quant.abi ? channel_quant : block_quant),
          threads(launch_size(v.at("threads"))), shared(launch_size(v.at("shared_bytes"))),
          max_k(launch_size(v.at("max_k"))),
          vector(v.at("aligned")),
          stride_multiple(launch_size(v.value("stride_multiple",json(0u)))),
          ctas_per_row(launch_size(v.value("ctas_per_row",json(1u)))),
          max_m(launch_size(v.value("max_m",json(0u)))) {
        const auto tile = v.at("tile").get<std::array<unsigned,2>>();
        rows = tile[0];
        cols = tile[1];
        require(rows && cols && rows <= INT32_MAX && cols <= INT32_MAX && cols % layout.group_size == 0 &&
                threads && ctas_per_row && (ctas_per_row == 1 || (layout.per_row && rows == 1 && max_k)) &&
                (!stride_multiple || (vector && stride_multiple % 16 == 0)) &&
                (!max_k || (layout.per_row && max_k == cols)), "Invalid FP8 activation tile");
        for (const auto& mode : v.at("modes")) {
            require(mode.is_number_unsigned() && mode < functions.size(), "Invalid FP8 activation mode");
            mask |= 1u << mode.get<unsigned>();
        }
        require(mask, "Missing FP8 activation modes");
    }
    bool supports_grid(int, int k, unsigned max_y) const {
        return layout.per_row || (unsigned(k)+cols-1)/cols <= max_y;
    }
    bool supports(const ActivationKey& s) const {
        // A masked vector kernel accepts a shorter logical stride if every
        // row and both halves of a gated input retain the export's alignment.
        const int factor = (s.mode & 7) >= 5 ? 2 : 1;
        return (mask & (1u << s.mode)) && !s.dynamic && !s.weight &&
               s.stride % factor == 0 && s.stride / factor <= s.k &&
               s.k % (layout.per_row ? 32 : layout.group_size) == 0 &&
               (!vector || (s.aligned && (stride_multiple ? s.stride % stride_multiple == 0
                                                       : s.stride / factor == s.k))) &&
               (!max_m || unsigned(s.m) <= max_m) && uint64_t(s.m)*ctas_per_row <= INT32_MAX &&
               (!max_k || unsigned(s.k) <= max_k) &&
               int64_t(s.m)*std::max(s.k,s.stride) <= INT32_MAX;
    }
    bool valid(const ActivationKey&, const QuantArgs& a) const {
        return !(a.x & 1) && !a.meta && !((a.out | a.scales) & 15);
    }
    bool can_fuse(ShapeActivationQuant, int, CUdeviceptr, CUdeviceptr) const { return false; }
    size_t output_bytes(size_t k) const { return k + layout.scale_bytes(k); }

    template<class Load>
    void load_functions(Load load) {
        for (unsigned i=0; i<functions.size(); ++i) {
            if (!(mask & (1u<<i))) continue;
            auto fn = load("qact_"+std::to_string(i),3,3,threads,shared);
            int width;
            check(cuFuncGetAttribute(&width, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, fn), "cluster width");
            require(unsigned(std::max(width,1)) == ctas_per_row, "FP8 activation cluster size mismatch");
            functions[i] = fn;
        }
    }
    CUresult run(const ActivationKey& key, QuantArgs a, CUstream stream) const {
        int m=key.m, k=key.k, stride=key.stride;
        void* args[] = {&a.x,&a.out,&a.scales,&m,&k,&stride};
        return cuLaunchKernel(functions[key.mode], ((m+rows-1)/rows)*ctas_per_row,
                              layout.per_row ? 1 : (k+cols-1)/cols, 1,
                              threads,1,1,shared,stream,args,nullptr);
    }
};
} // namespace fp8
