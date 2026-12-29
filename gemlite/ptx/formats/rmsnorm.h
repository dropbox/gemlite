// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once
namespace rms {
constexpr ActivationLayout channel{"rmsnorm_fp8_channel_v1", nullptr, "fp32", 8, 1, 1, false, sizeof(float), true};
constexpr ActivationLayout block{"rmsnorm_fp8_block_v1", nullptr, "fp32", 8, 128, 1, false, sizeof(float)};

constexpr ActivationLayout mx8{"rmsnorm_mxfp8_v1", nullptr, "ue8m0", 8, 32, 128, false};
constexpr ActivationLayout mx4{"rmsnorm_mxfp4_v1", nullptr, "ue8m0", 4, 32, 128, false};
constexpr ActivationLayout nv4{"rmsnorm_nvfp4_v1", nullptr, "fp8e4nv", 4, 16, 1, false};

// One CTA or a CTA cluster owns a full row. The input may have an added residual and the
// norm weight may be a delta from one (GemmaRMSNorm).
struct Quant {
    const ActivationLayout& layout;
    const Format& consumer;
    unsigned threads, shared, width, min_k, ctas, min_m, max_m, padding_bytes;
    std::array<CUfunction,4> functions{};

    Quant(const ActivationLayout& fmt, const json& v, const Format& dense)
        : layout(fmt), consumer(dense),
          threads(launch_size(v.at("threads"))), shared(launch_size(v.at("shared_bytes"))),
          width(launch_size(v.at("max_k"))),
          min_k(launch_size(v.value("min_k", json(0u)))),
          ctas(launch_size(v.value("ctas_per_row", json(1u)))),
          min_m(launch_size(v.value("min_m", json(1u)))),
          max_m(launch_size(v.value("max_m", json(0u)))),
          padding_bytes(launch_size(v.value("padding_bytes", json(1024u)))) {
        require(threads && ctas && padding_bytes && width && min_k <= width &&
                (!max_m || min_m <= max_m) && width % consumer.k_alignment == 0,
                "Invalid RMSNorm tile");
    }
    bool padded_scales() const { return layout.scale_row_multiple > 1; }
    bool supports_grid(int, int, unsigned) const { return true; }
    bool supports(const ActivationKey& s) const {
        return unsigned(s.mode) < functions.size() && s.aligned && !s.dynamic && !s.weight &&
               unsigned(s.m) >= min_m && (!max_m || unsigned(s.m) <= max_m) && uint64_t(s.m)*ctas <= INT32_MAX &&
               s.stride == s.k && unsigned(s.k) >= min_k && unsigned(s.k) <= width && s.k % consumer.k_alignment == 0 &&
               int64_t(s.m) * s.k <= INT32_MAX;
    }
    bool valid(const ActivationKey& s, const QuantArgs& a) const {
        if (!a.gamma || bool(a.meta) != bool(consumer.has_alpha) || (a.meta & 3) ||
            ((a.x | a.gamma | a.out | a.scales | a.residual | a.updated) & 15) ||
            int64_t(s.m) * s.k > INT32_MAX) return false;
        // Disjoint byte ranges, except for the explicit in-place residual.
        const size_t elements = size_t(s.m) * s.k;
        const size_t rows = layout.scale_row_multiple;
        const size_t padded = (s.m + rows - 1) / rows * rows;
        struct Range { CUdeviceptr ptr; size_t bytes; };
        const Range buffers[] = {
            {a.x, elements * 2}, {a.gamma, size_t(s.k) * 2},
            {a.out, elements * layout.activation_bits / 8}, {a.scales, padded * layout.scale_bytes(s.k)},
            {a.meta, sizeof(float)}, {a.residual, elements * 2},
            {a.updated == a.residual ? 0 : a.updated, elements * 2},
        };
        for (size_t i = 1; i < std::size(buffers); ++i) {
            const auto& x = buffers[i];
            if (!x.ptr) continue;
            for (size_t j = 0; j < i; ++j) {
                const auto& y = buffers[j];
                if (!y.ptr) continue;
                const bool overlap = x.ptr < y.ptr ? y.ptr - x.ptr < x.bytes : x.ptr - y.ptr < y.bytes;
                require(!overlap, "RMSNorm buffers overlap");
            }
        }
        return true;
    }
    bool can_fuse(ShapeActivationQuant, int, CUdeviceptr, CUdeviceptr) const { return false; }
    size_t output_bytes(size_t k) const { return k * layout.activation_bits / 8 + layout.scale_bytes(k); }
    template<class Load>
    void load_functions(Load load) {
        for (unsigned mode = 0; mode < functions.size(); ++mode) {
            functions[mode] = load("rms_quant_" + std::to_string(mode), (mode < 2 ? 4 : 6) + bool(consumer.has_alpha),
                                   padded_scales() ? 3 : 2, threads, shared);
            int required;
            check(cuFuncGetAttribute(&required, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, functions[mode]),
                  "RMSNorm cluster width");
            require(unsigned(std::max(required, 1)) == ctas, "RMSNorm cluster size mismatch");
        }
    }
    CUresult run(const ActivationKey& key, QuantArgs a, CUstream stream) const {
        int k = key.k, m = key.m;
        void* args[9] = {&a.x, &a.gamma, &a.out, &a.scales};
        unsigned i = 4;
        if (a.meta) args[i++] = &a.meta;
        if (a.residual) {
            args[i++] = &a.residual;
            args[i++] = &a.updated;
        }
        args[i++] = &k;
        args[i++] = &a.epsilon;
        unsigned grid = m * ctas;
        if (padded_scales()) {
            args[i++] = &m;
            // Whole clusters fill the final W64 panel. Keep the return uniform.
            const auto rows = layout.scale_row_multiple;
            if (m % rows) grid += ctas * ((layout.scale_bytes(k) * rows + padding_bytes - 1) / padding_bytes);
        }
        return cuLaunchKernel(functions[key.mode], grid, 1, 1, threads, 1, 1, shared, stream, args, nullptr);
    }
};
} // namespace rms
