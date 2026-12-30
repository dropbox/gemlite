// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

namespace nv {
constexpr const char* legacy_abi = R"([
    ["a_ptr","*u8"],["b_ptr","*u8"],["c_ptr","*bf16"],["scales_ptr","*fp8e4nv"],
    ["zeros_ptr","*i32"],["scales_a_ptr","*fp8e4nv"],["M","i32"],["N","i32"],
    ["K","i32"],["M_CLOSEST","i32"],["stride_am","i32"],["stride_bn","i32"],
    ["stride_cm","i32"],["stride_meta_a_m","i32"],["stride_meta_g","i32"],
    ["load_scales_as_block","u1"],["meta_scale_norm_ptr","*fp32"],
    ["global_scratch","*u8"],["profile_scratch","*u8"]
])";

struct TiledScalars {
    CUdeviceptr b, sb, alpha;
    int m, n, k;
    unsigned workers;
    CUdeviceptr scratch;
};
static_assert(offsetof(TiledScalars, workers) == 36 && offsetof(TiledScalars, scratch) == 40);

struct LegacyScalars {
    CUdeviceptr a, b, c, sb, zero, sa;
    int m, n, k, bucket, ak, bk, cn, sak, sbn;
    uint32_t block;
    CUdeviceptr alpha, scratch, profile;
};
static_assert(sizeof(LegacyScalars) == 112);

constexpr const char* tiled_layout = "gemlite_nvfp4_w64_lane4";

Contract validate(const json& h, const glptx_format& f) {
    const auto& launch = h.at("launch");
    const auto& cfg = h.at("constexpr");
    const auto& constraints = h.at("constraints");
    const bool tail = constraints.value("m_tail", false);
    const auto tile = constraints.at("mnk_multiple").get<std::array<int, 3>>();
    require(cfg.at("elements_per_sample") == 8 / f.weight_bits &&
                cfg.at("W_nbits") == f.weight_bits && cfg.at("meta_dtype") == f.scale_dtype &&
                cfg.at("output_dtype") == f.output_dtype && cfg.at("acc_dtype") == f.acc_dtype &&
                cfg.at("stride_ak") == 1 && cfg.at("stride_bk") == 1 && cfg.at("stride_cn") == 1 &&
                cfg.at("stride_meta_a_g") == 1 && cfg.at("stride_meta_n") == 1 &&
                cfg.at("group_size") == f.group_size && !cfg.at("use_5d_scales").get<bool>(),
            "Unexpected NVFP4 data or scale layout");
    const bool stream = launch.value("scheduler", "") == "stream_k";
    const char* grid = stream ? "stream_k" : tail ? "ceil(M/BM)*(N/BN)" : "(M/BM)*(N/BN)";
    require(launch.at("grid") == grid && cfg.at("BLOCK_SIZE_M") == tile[0] && cfg.at("BLOCK_SIZE_N") == tile[1] &&
                cfg.at("BLOCK_SIZE_K") == tile[2] && cfg.at("EVEN_M") == !tail &&
                cfg.at("EVEN_N") && cfg.at("EVEN_K"), "Invalid PTX launch metadata");
    const bool packed = h.at("layout") == tiled_layout;
    const bool grid_stride = launch.value("scheduler", "") == "grid_stride";
    require(launch.value("persistent", false) == (stream || grid_stride) &&
            (!stream || (launch.contains("abi") && cfg.at("use_tma"))),
            "Unexpected persistent PTX scheduler");
    if (!launch.contains("abi")) {
        // Read-only compatibility for Triton baseline exports and v0 bundles.
        static const json base = parse_json(legacy_abi);
        json expect = base;
        if (packed) expect.push_back(json::array({"maps", "tensormap[5]"}));
        require(launch.at("params") == expect && cfg.at("use_tma") == packed, "Invalid legacy ABI");
        bool uses = packed && tile[0] >= 32 && launch.at("threads") >= 128;
        Contract c{packed ? Abi::LegacyW64 : Abi::Legacy, uses ? 5 : 0, tile[0], tile[0], tile[1]/f.group_size};
        c.scalar_bytes = sizeof(LegacyScalars);
        return c;
    }

    require(launch.at("abi") == f.abi && packed, "Unknown dense PTX ABI");
    const auto& maps = launch.at("tensor_maps");
    require(maps.is_array() && cfg.at("use_tma") == !maps.empty(), "Invalid tensor-map metadata");
    json expect = json::array();
    auto ptr = [&](const char* name) { expect.push_back(json::array({name, "ptr"})); };
    if (maps.empty()) {
        ptr("a"); ptr("b"); ptr("c"); ptr("sa");
    } else {
        ptr("b");
    }
    ptr("sb");
    if (f.has_alpha) ptr("alpha");
    for (auto name : {"m", "n", "k"}) expect.push_back(json::array({name, "i32"}));
    if (stream) {
        expect.push_back(json::array({"workers", "i32"}));
        ptr("scratch");
    }
    if (!maps.empty())
        expect.push_back(json::array({"maps", "tensormap[" + std::to_string(maps.size()) + "]"}));
    require(launch.at("params") == expect, "Unexpected native PTX parameters");
    if (maps.empty()) return {Abi::Scalar, 0, 0, 0, 0};
    require(maps.size() == 3 || maps.size() == 4, "Invalid NVFP4 map count");
    for (const auto& item : maps) {
        require(item.is_array() && item.size() == 4 && item.at(1).is_number_integer() &&
                    item.at(2).is_number_integer() && item.at(2) > 0 && item.at(2) <= 256 &&
                    item.at(3).is_number_integer(), "Invalid NVFP4 tensor map");
    }
    auto rows = [&](size_t i, const char* name, int width, int swizzle) {
        const auto& item = maps.at(i);
        require(item.at(0) == name && item.at(1) == width && item.at(3) == swizzle,
                "Invalid NVFP4 tensor map");
        return item.at(2).get<int>();
    };
    const int panel = tile[2] / (8 / f.activation_bits);
    require((panel == 64 || panel == 128) && tile[2] == panel * (8 / f.activation_bits),
            "Unsupported NVFP4 TMA panel");
    int a = rows(0, "a", panel, panel);
    require(rows(1, "sa", 16, 0) == a, "Mismatched scale map");
    const auto& width = maps.back().at(1);
    require(width == 32 || width == 64, "Invalid output tensor map width");
    const int cols = width.get<int>();
    Contract c{Abi::Tiled, int(maps.size()), a, rows(maps.size()-1, "c", cols, 2*cols),
            maps.size() == 4 ? rows(2, "sb", 128, 0) : 0, cols};
    c.panel_k = tile[2];
    if (stream) {
        c.reduction = Reduction::Stream;
        // Each worker owns complete pairs of K panels sharing one scale transfer.
        c.panel_k = launch_size(launch.at("panel_k"));
        require(c.panel_k == unsigned(2 * tile[2]), "Invalid NVFP4 Stream-K panel");
        c.max_splits = launch_size(launch.at("max_splits"));
        c.reduce_threads = launch_size(launch.at("reduce_threads"));
        c.reduce_shared = launch_size(launch.at("reduce_shared_bytes"));
        c.fractional_limit = launch_size(launch.at("fractional_limit"));
        c.pairwise_reduction = launch.value("pairwise_reduction", false);
        require(a == tile[0] && tile[1] <= 256 && c.reduce_threads && c.reduce_shared &&
                launch.at("partial_tile_bytes") == a * tile[1] * sizeof(float),
                "Invalid NVFP4 partial tile");
    }
    return c;
}

void encode_maps(Packet& buf, const Contract& cfg, const glptx_format& f, ShapeDense shape) {
    const auto [m,n,k] = shape;
    MapEncoder encode{buf.maps};
    const int steps = cfg.reduction == Reduction::Stream ? 2 : 1;
    const int cols = cfg.panel_k ? cfg.panel_k / steps / (8 / f.activation_bits) : 64;
    encode(0, CU_TENSOR_MAP_DATA_TYPE_UINT8, k/(8/f.activation_bits), m, cols, cfg.rows,
           cols == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B);
    encode(cfg.maps == 5 ? 2 : 1, CU_TENSOR_MAP_DATA_TYPE_UINT8, k/f.group_size, m, 16, cfg.rows,
           CU_TENSOR_MAP_SWIZZLE_NONE);
    if (cfg.sb_rows)
        encode(cfg.maps-2, CU_TENSOR_MAP_DATA_TYPE_UINT8, 128, uint64_t(k/f.group_size)*n/128,
               128, cfg.sb_rows, CU_TENSOR_MAP_SWIZZLE_NONE);
    encode(cfg.maps-1, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, m, cfg.output_cols, cfg.output_rows,
           cfg.output_cols == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B);
}

CUresult bind(Packet& buf, const Contract& cfg, int, CUdeviceptr, CUdeviceptr sb) {
    return cfg.sb_rows ? replace(buf.maps[cfg.maps-2], sb) : CUDA_SUCCESS;
}

template<class Plan>
CUresult fill(const Plan& p, const glptx_buffers& b, CUdeviceptr scratch,
              Packet& buf, bool fixed_weights) {
    const auto& cfg = p.contract;
    if (cfg.abi == Abi::Tiled) {
        // Both native sizes were validated at load. Constant lengths let
        // the compiler lower the copy directly, including initialized padding.
        if (cfg.maps == 3)
            std::memcpy(&buf, &p.maps->initial, offsetof(Packet, maps) + 3*sizeof(CUtensorMap));
        else
            std::memcpy(&buf, &p.maps->initial, offsetof(Packet, maps) + 4*sizeof(CUtensorMap));
        const auto [m,n,k] = p.shape;
        const TiledScalars args{b.b, b.b_scales, b.alpha, m, n, k, p.launch.grid, scratch};
        std::memcpy(buf.scalar, &args, sizeof(args));
    } else {
        auto s = p.shape;
        LegacyScalars data{b.a,b.b,b.c,b.b_scales,0,b.a_scales,s.m,s.n,s.k,p.kernel->bucket,
                           s.k/2,s.k/2,s.n,s.k/16,s.n,1,b.alpha,0,0};
        if (cfg.maps) std::memcpy(&buf, &p.maps->initial, p.bytes);
        else if (cfg.abi == Abi::LegacyW64) std::memset(&buf, 0, sizeof(buf));
        std::memcpy(buf.scalar, &data, sizeof(data));
        if (!cfg.maps) return CUDA_SUCCESS;
    }
    CUresult status = replace(buf.maps[0], b.a);
    if (status != CUDA_SUCCESS) return status;
    status = replace(buf.maps[cfg.maps == 5 ? 2 : 1], b.a_scales);
    if (status != CUDA_SUCCESS) return status;
    if (!fixed_weights) {
        status = bind(buf, cfg, p.shape.k, b.b, b.b_scales);
        if (status != CUDA_SUCCESS) return status;
    }
    return replace(buf.maps[cfg.maps-1], b.c);
}


constexpr ActivationLayout activation{
    "activation_nvfp4_v2", "activation_nvfp4_v1", "fp8e4nv", 4, 16, 16, true
};
constexpr Format dense(const char* layout, const char* pack, int k_alignment, int panel_k, int panel_n) {
    return {
        {"dense_nvfp4_v1", activation.scale_dtype, "bf16", "fp32", activation.activation_bits,
         4, activation.group_size, true, k_alignment, activation.scale_row_multiple},
        activation, layout, pack, "nvfp4_reduce", panel_k, panel_n, false, false,
        validate, encode_maps, fill<glptx_plan>, bind
    };
}
constexpr auto w64 = dense(tiled_layout, "gemlite_pack_nvfp4", 256, 128, 64);
constexpr auto linear = dense("gemlite_2d_e4m3_g16", nullptr, 256, 128, 1);

// Named entries select the generated GemLite fragment once at setup.
// The grid dimensions remain runtime values for all input widths.
struct QuantEntries {
    CUfunction pack = nullptr, amax = nullptr, decode = nullptr, wide = nullptr;
    CUfunction flat = nullptr, max8 = nullptr;
};

static bool fused_v2(const DeviceInfo& device, int m, int stride, int k, int mode, CUdeviceptr x, CUdeviceptr out) {
    if (m <= 0 || k <= 0 || mode < 0 || mode > 15 || (x & 15) || (out & 3)) return false;
    const int activation = mode & 7;
    const int64_t width = (activation >= 5 ? 2LL : 1LL) * k;
    const int limit = activation == 0 || activation == 5 ? 32768 : 8192;
    // The generated decode and wide entries consume 8 and 32 values per thread.
    // Respect the kernel's own bounds as well as the device launch limit.
    const int64_t elements = int64_t(m) * k;
    const int per_thread = elements <= 8192 ? 8 : 32;
    return stride == width && elements <= limit && elements <= int64_t(device.max_threads) * per_thread;
}

static CUresult run_generated(const QuantEntries& f, const DeviceInfo& device, unsigned max_blocks, unsigned cta,
                              unsigned decode_vectors, ShapeActivationQuant s,
                              int mode, bool dynamic, CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales,
                              CUdeviceptr meta, CUdeviceptr scratch, CUdeviceptr weight, CUstream stream) {
    if (out & 3) return CUDA_ERROR_INVALID_VALUE;
    int m = s.m, stride = s.stride, k = s.k;
    if (dynamic && fused_v2(device,m, stride, k, mode, x, out)) {
        void* args[] = {&x, &out, &scales, &meta, &weight, &m, &stride, &k};
        const unsigned per_warp = m*k <= 8192 ? decode_vectors*256 : 256;
        unsigned threads = std::min(unsigned(device.max_threads), (unsigned(m)*k+per_warp-1)/per_warp*32);
        return cuLaunchKernel(m*k <= 8192 ? f.decode : f.wide, 1,1,1,threads,1,1,128,stream,args,nullptr);
    }
    bool flat = f.flat && stride == k && !(x & 15);
    const unsigned reduce_threads = cta ? cta : 256;
    const unsigned span = reduce_threads * 8;
    const unsigned columns = (unsigned(k) + span-1) / span;
    const unsigned rows = std::min(unsigned(device.max_grid_y), unsigned(m));
    if (dynamic) {
        if (!scratch) return CUDA_ERROR_INVALID_VALUE;
        auto status = cuMemsetD32Async(scratch, 0, 1, stream);
        if (status != CUDA_SUCCESS) return status;
        unsigned gx = flat ? std::min(max_blocks, (unsigned(m)*k+span-1)/span) : columns;
        unsigned gy = flat ? 1 : std::min(rows, std::max(1u,max_blocks/columns));
        void* args[] = {&x, &scratch, &m, &stride, &k};
        status = cuLaunchKernel(flat ? f.max8 : f.amax, gx,gy,1,reduce_threads,1,1,128,stream,args,nullptr);
        if (status != CUDA_SUCCESS) return status;
    }
    // Spread small grids over more SMs. Each lane handles eight values.
    const unsigned threads = cta ? cta : (unsigned(m)*k <= 524288 ? 64 : 256);
    const unsigned padded = (unsigned(m)+15)&~15u;
    const unsigned width = threads * 8;
    const unsigned gx = ((flat ? padded : 1)*k + width-1) / width;
    const unsigned gy = flat ? 1 : std::min(unsigned(device.max_grid_y), padded);
    void* args[] = {&x, &out, &scales, &meta, &scratch, &weight, &m, &stride, &k};
    return cuLaunchKernel(flat ? f.flat : f.pack, gx,gy,1,threads,1,1,0,stream,args,nullptr);
}

struct Quant {
    const DeviceInfo& device;
    bool generated;
    CUfunction reduce = nullptr, pack = nullptr, decode = nullptr;
    std::array<QuantEntries,16> modes{};
    unsigned max_blocks, threads, decode_vectors;

    Quant(const json& row, const json& variant, const DeviceInfo& info)
        : device(info), generated(row.at("abi") == activation.abi), max_blocks(info.sms*4),
          threads(variant.value("threads", 0u)), decode_vectors(variant.value("decode_vectors", 1u)) {
        require((threads == 0 || (threads <= 256 && threads % 32 == 0)) &&
                (decode_vectors == 1 || decode_vectors == 2), "Invalid NVFP4 activation launch parameters");
    }
    bool supports_grid(int, int, unsigned) const { return true; }
    bool supports(const ActivationKey& s) const {
        const int divisor = (s.mode & 7) >= 5 ? 2 : 1;
        return s.stride % divisor == 0 && s.k >= s.stride / divisor &&
               s.k % 16 == 0 && (int64_t(s.m) + 15) * s.k <= INT32_MAX;
    }
    bool can_fuse(ShapeActivationQuant s, int mode, CUdeviceptr x, CUdeviceptr out) const {
        mode &= ~GLPTX_DYNAMIC_SCALE;
        return generated ? fused_v2(device,s.m,s.stride,s.k,mode,x,out)
                         : glptx_quantize_fused(s.m,s.stride,s.k,mode,x,out);
    }
    bool valid(const ActivationKey& key, const QuantArgs& args) const {
        const auto x = args.x, out = args.out;
        const auto meta = args.meta, scratch = args.scratch, weight = args.weight;
        if (!meta || ((x|out)&1) || ((meta|scratch)&3) || meta == scratch ||
            (weight && (!key.dynamic || !generated || (weight&3) || weight==meta || weight==scratch)))
            return false;
        return (!generated || !(out&3)) && (!key.dynamic || scratch ||
                can_fuse({key.m,key.stride,key.k},key.mode,x,out));
    }
    size_t output_bytes(size_t k) const { return k/2 + k/16; }
    template<class Load>
    void load_functions(Load load) {
        if (generated) {
            for (size_t i = 0; i < modes.size(); ++i) {
                auto& f = modes[i];
                auto suffix = "_" + std::to_string(i);
                f.amax = load("nvfp4_amax" + suffix, 2, 3);
                f.pack = load("nvfp4_pack" + suffix, 6, 3);
                f.decode = load("nvfp4_decode" + suffix, 5, 3);
                if (i % 8 == 0 || i % 8 == 5)
                    f.wide = load("nvfp4_wide" + suffix, 5, 3);
                if (i % 8 == 0) {
                    f.flat = load("nvfp4_flat" + suffix, 6, 3);
                    f.max8 = load("nvfp4_max8" + suffix, 2, 3);
                }
            }
        } else {
            reduce = load("nvfp4_amax", 2, 4);
            pack = load("nvfp4_pack", 5, 4);
            decode = load("nvfp4_decode", 4, 4);
        }
    }

    CUresult run(const ActivationKey& key, QuantArgs data, CUstream stream) const {
        auto [m,stride,k,mode,dynamic,weighted,aligned] = key;
        auto x = data.x, out = data.out, scales = data.scales;
        auto meta = data.meta, scratch = data.scratch, weight = data.weight;
        if (generated)
            return run_generated(modes[mode], device, max_blocks, threads, decode_vectors, {m,stride,k},
                                 mode, dynamic, x,out,scales,meta,scratch,weight,stream);
        const bool vector = stride == k && !(mode & 7) && !(x & 15) && !(out & 3);
        if (dynamic && glptx_quantize_fused(m, stride, k, mode, x, out)) {
            auto threads = ((unsigned(m)*k/8 + 31) / 32) * 32;
            void* args[] = {&x,&out,&scales,&meta,&m,&stride,&k,&mode};
            return cuLaunchKernel(decode,1,1,1,threads,1,1,0,stream,args,nullptr);
        }
        if (dynamic) {
            if (!scratch) return CUDA_ERROR_INVALID_VALUE;
            auto status = cuMemsetD32Async(scratch, 0, 1, stream);
            if (status != CUDA_SUCCESS) return status;
            auto blocks = std::min(max_blocks, (unsigned(m)*k/(vector ? 8 : 1) + 255)/256);
            void* args[] = {&x,&scratch,&m,&stride,&k,&mode};
            status = cuLaunchKernel(reduce,blocks,1,1,256,1,1,0,stream,args,nullptr);
            if (status != CUDA_SUCCESS) return status;
        }
        auto blocks = (((unsigned(m)+15)&~15u) * (k/(vector ? 8 : 4)) + 255)/256;
        void* args[] = {&x,&out,&scales,&meta,&scratch,&m,&stride,&k,&mode};
        return cuLaunchKernel(pack,blocks,1,1,256,1,1,0,stream,args,nullptr);
    }
};
} // namespace nv
