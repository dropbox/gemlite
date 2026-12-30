// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

namespace glptx_detail {
namespace attn {

struct LoadedFunc {
    CUmodule module = nullptr;
    CUfunction func = nullptr;
    unsigned threads = 128;
    unsigned shared_bytes = 0;

    void destroy() {
        if (module) {
            cuModuleUnload(module);
            module = nullptr;
            func = nullptr;
        }
    }
};

struct KernelEntry {
    std::string file;
    std::string role;  // "prefill", "verify", "decode"
    int block_m = 64;
    int block_n = 32;
    int max_ht = 16;
    int max_g = 0;     // 0 = arbitrary G
    bool split_k = false;
    bool has_nq = true;
    LoadedFunc lf;
};

struct ReducerEntry {
    std::string name;  // "c1", "c2", "c4", ...
    uint32_t dim_chunks = 1;
    LoadedFunc lf;
};

struct BucketKey {
    int b = 0, q = 0, kv = 0, h_q = 0, h_kv = 0, causal = 0;
    int m = 0;  // Required by gemlite_ptx::tuning::Tuner ("bucket_m")

    bool operator==(const BucketKey& o) const noexcept {
        return b == o.b && q == o.q && kv == o.kv &&
               h_q == o.h_q && h_kv == o.h_kv && causal == o.causal;
    }

    size_t hash() const noexcept {
        uint64_t h = uint64_t(uint32_t(b))      * 0x9e3779b97f4a7c15ULL;
        h ^= uint64_t(uint32_t(q))              * 0xbf58476d1ce4e5b9ULL;
        h ^= uint64_t(uint32_t(kv))             * 0x94d049bb133111ebULL;
        h ^= uint64_t(uint32_t(h_q))            * 0x517cc1b727220a95ULL;
        h ^= uint64_t(uint32_t(h_kv))           * 0x2545f4914f6cdd1dULL;
        h ^= uint64_t(uint32_t(causal))         * 0x9e3779b9ULL;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return size_t(h);
    }

    std::string str() const {
        return std::to_string(b) + "x" + std::to_string(q) + "x" + std::to_string(kv) +
               "x" + std::to_string(h_q) + "x" + std::to_string(h_kv) + "x" + std::to_string(causal);
    }
};

struct Choice {
    int kernel = 0;
    int splits = 1;
    int reduce = -1;  // -1 = auto, else index into glptx_attn::reducers

    bool operator==(const Choice& o) const noexcept {
        return kernel == o.kernel && splits == o.splits && reduce == o.reduce;
    }
};

struct ChoiceEntry {
    Choice choice;
    const ChoiceEntry* resolved() const noexcept { return this; }
};

inline int snap_bucket(int val, const std::vector<int>& buckets) noexcept {
    if (buckets.empty()) return val;
    for (int b : buckets) {
        if (val <= b) return b;
    }
    return buckets.back();
}

inline int choose_ht(int G, int max_q, int max_ht) noexcept {
    if (G > 0 && (G & (G - 1)) == 0)
        return std::min(G, max_ht);
    if (max_q == 1) {
        int ht = 1;
        while (ht < G && ht < max_ht) ht <<= 1;
        return ht;
    }
    return 1;
}

inline bool parse_bucket_key(const std::string& s, BucketKey& out) {
    int vals[6] = {0};
    size_t pos = 0;
    for (int i = 0; i < 6; ++i) {
        size_t x = s.find('x', pos);
        if (i < 5 && x == std::string::npos) return false;
        if (i == 5 && x != std::string::npos) return false;
        auto sv = std::string_view(s).substr(pos, x == std::string::npos ? s.size() - pos : x - pos);
        auto [p, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), vals[i]);
        if (ec != std::errc() || p != sv.data() + sv.size()) return false;
        pos = (x == std::string::npos) ? s.size() : x + 1;
    }
    out = {vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[1]};
    return true;
}

inline std::vector<size_t> expected_attn_param_sizes(bool is_reducer, bool split_k, bool has_nq, int kv_elem_bytes) {
    std::vector<size_t> sizes;
    if (is_reducer) {
        // po, plse, o (3x8), sot, soh (2x8), h_q, splits, max_splits (3x4)
        sizes.insert(sizes.end(), 5, 8u);
        sizes.insert(sizes.end(), 3, 4u);
        return sizes;
    }
    if (!split_k) {
        // q, k, v, o, cuq, sl, bt (7x8), scale [+ v_scale], win, causal (3 or 4 x4),
        // sqt..sbt (11x8), nq, G, ht, hg, page_shift, page_mask (6x4)
        sizes.insert(sizes.end(), 7, 8u);
        sizes.insert(sizes.end(), kv_elem_bytes == 1 ? 4 : 3, 4u);
        sizes.insert(sizes.end(), 11, 8u);
        sizes.insert(sizes.end(), 6, 4u);
        return sizes;
    }
    // q, k, v, o, po, plse, cuq, sl, bt (9x8), scale [+ v_scale], win, causal, splits, H_q, max_splits (6 or 7 x4),
    // sqt..sbt (11x8), [nq], G, ht, hg, page_shift, page_mask (5 or 6 x4)
    sizes.insert(sizes.end(), 9, 8u);
    sizes.insert(sizes.end(), kv_elem_bytes == 1 ? 7 : 6, 4u);
    sizes.insert(sizes.end(), 11, 8u);
    sizes.insert(sizes.end(), has_nq ? 6 : 5, 4u);
    return sizes;
}

inline LoadedFunc load_ptx_func(const fs::path& dir, const json& v, const std::string& target,
                                const std::vector<size_t>& param_sizes) {
    const std::string filename = v.at("file").get<std::string>();
    const fs::path fpath(filename);
    require(!filename.empty() && filename != "." && filename != ".." &&
            fpath == fpath.filename() && fpath.extension() == ".ptx",
            "Expected local attention PTX filename");
    const std::string entry = v.at("entry").get<std::string>();
    require(!entry.empty() && entry.find('\0') == std::string::npos, "Invalid attention PTX entry symbol");
    const std::string expected_sha = v.at("body_sha256").get<std::string>();
    const unsigned threads = launch_size(v.at("threads"));
    const unsigned shared = launch_size(v.at("shared_bytes"));

    const std::string text = read_file(dir / fpath);
    require(text.find(".target " + target) != std::string::npos,
            "Attention PTX target mismatch in " + filename);
    require(sha256(text) == expected_sha,
            "Attention PTX checksum mismatch in " + filename);

    std::string cubin;
    const void* image = text.c_str();
    if (auto ptxas = configured_ptxas(); !ptxas.empty()) {
        cubin = compile_with_ptxas(text, expected_sha, extract_ptx_target(text), ptxas);
        image = cubin.data();
    }

    LoadedFunc lf;
    lf.threads = threads;
    lf.shared_bytes = shared;
    char log[4096] = {};
    CUjit_option opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* vals[2] = {log, reinterpret_cast<void*>(sizeof(log))};
    CUresult st = cuModuleLoadDataEx(&lf.module, image, 2, opts, vals);
    if (st != CUDA_SUCCESS) {
        check(st, (std::string("load attention PTX ") + filename + ": " + log).c_str());
    }
    try {
        check(cuModuleGetFunction(&lf.func, lf.module, entry.c_str()),
              ("cuModuleGetFunction " + entry).c_str());
        configure_launch(lf.func, threads, shared);
        size_t offset = 0, size = 0;
        for (size_t i = 0; i < param_sizes.size(); ++i) {
            check(cuFuncGetParamInfo(lf.func, i, &offset, &size), "attention cuFuncGetParamInfo");
            require(size == param_sizes[i], "Attention PTX parameter ABI mismatch in " + filename);
        }
        require(cuFuncGetParamInfo(lf.func, param_sizes.size(), &offset, &size) == CUDA_ERROR_INVALID_VALUE,
                "Extra attention PTX parameters in " + filename);
    } catch (...) {
        lf.destroy();
        throw;
    }
    return lf;
}

} // namespace attn
} // namespace glptx_detail

struct glptx_attn {
    CUcontext ctx = nullptr;
    int sm_count = 0;
    int head_dim = 128;
    int kv_elem_bytes = 2;
    bool retune = false;
    std::shared_ptr<tune::Options> options;
    mutable tune::Tuner tuner;
    std::vector<glptx_detail::attn::KernelEntry> kernels;
    std::vector<glptx_detail::attn::ReducerEntry> reducers;
    std::vector<int> b_buckets;
    std::vector<int> q_buckets;
    std::vector<int> kv_buckets;
    mutable Selections<glptx_detail::attn::BucketKey, glptx_detail::attn::ChoiceEntry> selected;
    mutable std::deque<glptx_detail::attn::ChoiceEntry> owned_choices;
    mutable std::mutex writer;

    explicit glptx_attn(std::shared_ptr<tune::Options> opts, bool retune_flag)
        : retune(retune_flag), options(std::move(opts)), tuner(options) {}

    ~glptx_attn() {
        CUcontext prev = nullptr;
        bool switched = false;
        if (ctx && cuCtxGetCurrent(&prev) == CUDA_SUCCESS && prev != ctx) {
            if (cuCtxPushCurrent(ctx) == CUDA_SUCCESS) switched = true;
        }
        for (auto& k : kernels) k.lf.destroy();
        for (auto& r : reducers) r.lf.destroy();
        if (switched) {
            CUcontext dummy = nullptr;
            cuCtxPopCurrent(&dummy);
        }
    }

    int find_kernel(const std::string& file) const {
        for (size_t i = 0; i < kernels.size(); ++i) {
            if (kernels[i].file == file) return int(i);
        }
        throw std::runtime_error("Unknown attention PTX kernel: " + file);
    }

    int find_reducer(const std::string& name) const noexcept {
        for (size_t i = 0; i < reducers.size(); ++i) {
            if (reducers[i].name == name) return int(i);
        }
        return -1;
    }

    int default_reducer_index(int64_t qh) const noexcept {
        if (reducers.empty()) return 0;
        if (qh <= 128 && reducers.size() > 1) return int(reducers.size()) - 1;
        return 0;
    }

    std::string choice_label(const glptx_detail::attn::Choice& c) const {
        std::string s = kernels[c.kernel].file + "@sp=" + std::to_string(c.splits);
        if (c.splits > 1 && !reducers.empty()) {
            const int ri = (c.reduce >= 0 && c.reduce < int(reducers.size())) ? c.reduce : 0;
            s += "@" + reducers[ri].name;
        }
        return s;
    }

    glptx_detail::attn::ChoiceEntry* store_choice(const glptx_detail::attn::Choice& ch) const {
        owned_choices.push_back(glptx_detail::attn::ChoiceEntry{ch});
        return &owned_choices.back();
    }

    int first_role_kernel(const char* role, int G) const noexcept {
        int best = -1;
        for (size_t i = 0; i < kernels.size(); ++i) {
            const auto& k = kernels[i];
            if (k.role != role) continue;
            if (k.max_g > 0 && G > k.max_g) continue;
            if (best < 0) best = int(i);
        }
        return best;
    }

    void tile_dims(const glptx_detail::attn::KernelEntry& k, int G, int max_q,
                   int& ht, int& bq, int& hg, int& nq) const noexcept {
        if (kv_elem_bytes == 1 && k.role == "decode") {
            ht = glptx_detail::attn::choose_ht(G, 1, k.max_ht);
            bq = 1;
        } else {
            ht = glptx_detail::attn::choose_ht(G, max_q, k.max_ht);
            bq = k.block_m / ht;
        }
        hg = (G + ht - 1) / ht;
        nq = (max_q + bq - 1) / bq;
    }

    glptx_detail::attn::Choice heuristic(int num_seqs, int max_q, int eff_kv, int h_q, int h_kv) const noexcept {
        using namespace glptx_detail::attn;
        const int G = h_q / h_kv;
        if (max_q > 32) {
            int kid_big = -1, kid_small = -1;
            for (size_t i = 0; i < kernels.size(); ++i) {
                if (kernels[i].role != "prefill") continue;
                if (kid_big < 0 || kernels[i].block_m > kernels[kid_big].block_m ||
                    (kernels[i].block_m == kernels[kid_big].block_m &&
                     kernels[i].block_n > kernels[kid_big].block_n))
                    kid_big = int(i);
                if (kid_small < 0 || kernels[i].block_m < kernels[kid_small].block_m ||
                    (kernels[i].block_m == kernels[kid_small].block_m &&
                     kernels[i].block_n < kernels[kid_small].block_n))
                    kid_small = int(i);
            }
            if (kid_big < 0) return {0, 1, -1};
            if (kid_big == kid_small) return {kid_big, 1, -1};
            int ht = 1, bq = 1, hg = 1, nq = 1;
            tile_dims(kernels[kid_big], G, max_q, ht, bq, hg, nq);
            const int64_t ctas = int64_t(num_seqs) * h_kv * hg * nq;
            return {ctas <= int64_t(sm_count) * 4 ? kid_small : kid_big, 1, -1};
        }

        int kid = -1, min_tiles = 4, max_sp = 64;
        if (max_q == 1) {
            // Prefer GQA<=8 specialized kernel when compatible, else any decode kernel
            for (size_t i = 0; i < kernels.size(); ++i) {
                const auto& k = kernels[i];
                if (k.role != "decode") continue;
                if (k.max_g > 0 && G > k.max_g) continue;
                if (G <= 8 && k.block_m == 8) { kid = int(i); break; }
                if (kid < 0) kid = int(i);
            }
            min_tiles = (eff_kv <= 4096) ? 8 : 4;
            max_sp = 64;
        } else {
            kid = first_role_kernel("verify", G);
            if (kid < 0) kid = first_role_kernel("decode", G);
            min_tiles = 2;
            max_sp = 94;
        }
        if (kid < 0) kid = 0;
        const auto& spc = kernels[kid];
        int ht = 1, bq = 1, hg = 1, nq = 1;
        tile_dims(spc, G, max_q, ht, bq, hg, nq);
        const int base_ctas = std::max(1, num_seqs * h_kv * hg * nq);
        const int total_tiles = std::max(1, (eff_kv + spc.block_n - 1) / spc.block_n);
        const int max_useful = std::min(max_sp, std::max(1, total_tiles / min_tiles));
        int splits = 1;
        if (spc.split_k && max_useful > 1 && base_ctas < 2 * sm_count) {
            splits = std::max(1, std::min((2 * sm_count) / base_ctas, max_useful));
        }
        const int red = (splits > 1) ? default_reducer_index(int64_t(num_seqs) * max_q * h_q) : -1;
        return {kid, splits, red};
    }

    void enumerate_candidates(const glptx_attn_args& a, int eff_kv, tune::Mode mode,
                              std::vector<glptx_detail::attn::Choice>& out) const {
        using namespace glptx_detail::attn;
        const int G = a.h_q / a.h_kv;
        const bool can_split = (a.partial_o != 0 && a.partial_lse != 0 && a.max_splits > 1);
        const int sp_cap = can_split ? std::min(a.max_splits, 94) : 1;
        const int default_red = default_reducer_index(int64_t(a.total_q_tokens) * a.h_q);
        const bool try_all_red = (mode == tune::Mode::Max) && (int64_t(a.total_q_tokens) * a.h_q <= 1024);

        auto add_unique = [&](Choice c) {
            if (c.splits <= 1) { c.splits = 1; c.reduce = -1; }
            for (const auto& existing : out) {
                if (existing == c) return;
            }
            out.push_back(c);
        };

        auto add_split_sweeps = [&](int kid, int min_tiles_per_split) {
            const auto& spc = kernels[kid];
            int ht = 1, bq = 1, hg = 1, nq = 1;
            tile_dims(spc, G, a.max_q_len, ht, bq, hg, nq);
            const int base_ctas = std::max(1, a.num_seqs * a.h_kv * hg * nq);
            const int total_tiles = std::max(1, (eff_kv + spc.block_n - 1) / spc.block_n);
            const int max_useful = std::min(sp_cap, std::max(1, total_tiles / std::max(1, min_tiles_per_split)));

            std::vector<int> sp_list;
            if (mode == tune::Mode::Max) {
                static constexpr int kMaxSplits[] = {1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 14, 16, 20, 23, 24, 32, 47, 48, 64, 94};
                for (int s : kMaxSplits) {
                    if (s <= max_useful) sp_list.push_back(s);
                }
                for (int w = 1; w <= 3; ++w) {
                    const int s = (w * sm_count) / base_ctas;
                    if (s >= 1 && s <= max_useful) sp_list.push_back(s);
                }
                if (max_useful > 1) sp_list.push_back(max_useful);
            } else {
                sp_list.push_back(1);
                const int target = std::max(1, (2 * sm_count) / base_ctas);
                for (int s : {target / 2, target, target * 2, sm_count / base_ctas, (3 * sm_count) / base_ctas}) {
                    if (s >= 1 && s <= max_useful) sp_list.push_back(s);
                }
                if (max_useful > 1) sp_list.push_back(std::min(max_useful, 16));
            }
            for (int s : sp_list) {
                // Canonicalize redundant splits (avoid launching empty-split CTAs when ceil(tiles/s) doesn't need all s splits)
                if (s > 1) {
                    const int tps = (total_tiles + s - 1) / s;
                    s = (total_tiles + tps - 1) / tps;
                }
                if (s <= 1) {
                    add_unique({kid, 1, -1});
                } else if (try_all_red) {
                    for (size_t ri = 0; ri < reducers.size(); ++ri) {
                        add_unique({kid, s, int(ri)});
                    }
                } else {
                    add_unique({kid, s, default_red});
                }
            }
        };

        if (a.max_q_len > 32) {
            for (size_t i = 0; i < kernels.size(); ++i) {
                if (kernels[i].role == "prefill") add_unique({int(i), 1, -1});
            }
            return;
        }
        if (a.max_q_len == 1) {
            for (size_t i = 0; i < kernels.size(); ++i) {
                const auto& k = kernels[i];
                if (k.role != "decode") continue;
                if (k.max_g > 0 && G > k.max_g) continue;
                const int min_tps = (k.lf.threads <= 32) ? 1 : 2;
                add_split_sweeps(int(i), min_tps);
            }
            return;
        }
        // 2 <= max_q_len <= 32 (verify, drafter, small prefill)
        for (size_t i = 0; i < kernels.size(); ++i) {
            const auto& k = kernels[i];
            if (k.max_g > 0 && G > k.max_g) continue;
            if (k.role == "verify") add_split_sweeps(int(i), 1);
            else if (k.role == "decode") {
                const int min_tps = (k.lf.threads <= 32) ? 1 : 2;
                add_split_sweeps(int(i), min_tps);
            }
            else if (k.role == "prefill") add_unique({int(i), 1, -1});
        }
    }

    CUresult launch_choice(const glptx_attn_args& a, glptx_detail::attn::Choice ch) const {
        using namespace glptx_detail::attn;
        const int G = a.h_q / a.h_kv;
        if (ch.kernel < 0 || ch.kernel >= int(kernels.size())) return CUDA_ERROR_INVALID_VALUE;
        if (kernels[ch.kernel].max_g > 0 && G > kernels[ch.kernel].max_g) {
            const int alt = first_role_kernel(kernels[ch.kernel].role.c_str(), G);
            if (alt < 0) return CUDA_ERROR_INVALID_VALUE;
            ch.kernel = alt;
        }

        const auto& spec = kernels[ch.kernel];
        const auto& lf = spec.lf;
        if (!lf.func) return CUDA_ERROR_NOT_FOUND;

        int splits = spec.split_k ? std::max(1, ch.splits) : 1;
        if (splits > 1) {
            if (!a.partial_o || !a.partial_lse || a.max_splits <= 1) {
                splits = 1;
            } else if (splits > a.max_splits) {
                splits = a.max_splits;
            }
        }

        int i_ht = 1, i_bq = 1, i_hg = 1, i_nq = 1;
        tile_dims(spec, G, a.max_q_len, i_ht, i_bq, i_hg, i_nq);
        const uint32_t ht = uint32_t(i_ht);
        const uint32_t hg = uint32_t(i_hg);
        const uint32_t nq = uint32_t(i_nq);
        const uint32_t page_shift = uint32_t(__builtin_ctz(uint32_t(a.page_size)));
        const uint32_t page_mask = uint32_t(a.page_size - 1);
        const uint32_t u_hq = uint32_t(a.h_q);
        const uint32_t u_max_sp = uint32_t(std::max(1, a.max_splits));
        const uint32_t u_G = uint32_t(G);
        int win = a.window_size;
        int causal = a.is_causal ? 1 : 0;
        float scale = a.scale_log2e;
        float v_scale = a.v_scale;

        CUdeviceptr q = a.q, k = a.k_cache, v = a.v_cache, o = a.out;
        CUdeviceptr po = a.partial_o, plse = a.partial_lse;
        CUdeviceptr cuq = a.cu_seqlens_q, sl = a.seq_lens, bt = a.block_table;
        uint64_t sqt = a.sq_tok, sqh = a.sq_head, sot = a.so_tok, soh = a.so_head;
        uint64_t skb = a.sk_blk, skp = a.sk_pos, skh = a.sk_head;
        uint64_t svb = a.sv_blk, svp = a.sv_pos, svh = a.sv_head;
        uint64_t sbt = a.sbt_seq;

        if (!spec.split_k) {
            void* params[30];
            int idx = 0;
            params[idx++] = &q;
            params[idx++] = &k;
            params[idx++] = &v;
            params[idx++] = &o;
            params[idx++] = &cuq;
            params[idx++] = &sl;
            params[idx++] = &bt;
            params[idx++] = &scale;
            if (kv_elem_bytes == 1) params[idx++] = &v_scale;
            params[idx++] = &win;
            params[idx++] = &causal;
            params[idx++] = &sqt;
            params[idx++] = &sqh;
            params[idx++] = &sot;
            params[idx++] = &soh;
            params[idx++] = &skb;
            params[idx++] = &skp;
            params[idx++] = &skh;
            params[idx++] = &svb;
            params[idx++] = &svp;
            params[idx++] = &svh;
            params[idx++] = &sbt;
            params[idx++] = const_cast<uint32_t*>(&nq);
            params[idx++] = const_cast<uint32_t*>(&u_G);
            params[idx++] = const_cast<uint32_t*>(&ht);
            params[idx++] = const_cast<uint32_t*>(&hg);
            params[idx++] = const_cast<uint32_t*>(&page_shift);
            params[idx++] = const_cast<uint32_t*>(&page_mask);
            return cuLaunchKernel(lf.func,
                                  uint32_t(a.h_kv) * hg, nq, uint32_t(a.num_seqs),
                                  lf.threads, 1, 1, lf.shared_bytes, a.stream, params, nullptr);
        }

        void* params[34];
        int idx = 0;
        params[idx++] = &q;
        params[idx++] = &k;
        params[idx++] = &v;
        params[idx++] = &o;
        params[idx++] = &po;
        params[idx++] = &plse;
        params[idx++] = &cuq;
        params[idx++] = &sl;
        params[idx++] = &bt;
        params[idx++] = &scale;
        if (kv_elem_bytes == 1) params[idx++] = &v_scale;
        params[idx++] = &win;
        params[idx++] = &causal;
        params[idx++] = &splits;
        params[idx++] = const_cast<uint32_t*>(&u_hq);
        params[idx++] = const_cast<uint32_t*>(&u_max_sp);
        params[idx++] = &sqt;
        params[idx++] = &sqh;
        params[idx++] = &sot;
        params[idx++] = &soh;
        params[idx++] = &skb;
        params[idx++] = &skp;
        params[idx++] = &skh;
        params[idx++] = &svb;
        params[idx++] = &svp;
        params[idx++] = &svh;
        params[idx++] = &sbt;
        if (spec.has_nq) params[idx++] = const_cast<uint32_t*>(&nq);
        params[idx++] = const_cast<uint32_t*>(&u_G);
        params[idx++] = const_cast<uint32_t*>(&ht);
        params[idx++] = const_cast<uint32_t*>(&hg);
        params[idx++] = const_cast<uint32_t*>(&page_shift);
        params[idx++] = const_cast<uint32_t*>(&page_mask);

        CUresult st = cuLaunchKernel(lf.func,
                                     nq * hg, uint32_t(splits), uint32_t(a.num_seqs * a.h_kv),
                                     lf.threads, 1, 1, lf.shared_bytes, a.stream, params, nullptr);
        if (st != CUDA_SUCCESS || splits <= 1) return st;

        const int red_id = (ch.reduce >= 0 && ch.reduce < int(reducers.size()))
            ? ch.reduce
            : default_reducer_index(int64_t(a.total_q_tokens) * a.h_q);
        const auto& red = reducers[red_id];
        void* rparams[] = {
            &po, &plse, &o, &sot, &soh,
            const_cast<uint32_t*>(&u_hq), &splits, const_cast<uint32_t*>(&u_max_sp),
        };
        return cuLaunchKernel(red.lf.func,
                              uint32_t(a.total_q_tokens), u_hq, red.dim_chunks,
                              red.lf.threads, 1, 1, red.lf.shared_bytes, a.stream, rparams, nullptr);
    }

    glptx_detail::attn::Choice resolve_choice(const glptx_attn_args& a, int eff_kv) const {
        using namespace glptx_detail::attn;
        const int bb = snap_bucket(a.num_seqs, b_buckets);
        const int qb = snap_bucket(a.max_q_len, q_buckets);
        const int kvb = snap_bucket(eff_kv, kv_buckets);
        const BucketKey group{bb, qb, kvb, a.h_q, a.h_kv, a.is_causal ? 1 : 0, qb};
        const auto mode = tuner.options->policy.load();

        if (auto* hit = selected.find(group, mode)) return hit->choice;

        std::lock_guard<std::mutex> guard(writer);
        if (auto* hit = selected.find(group, mode)) return hit->choice;

        CUstreamCaptureStatus capture = CU_STREAM_CAPTURE_STATUS_NONE;
        glptx_detail::check(cuStreamIsCapturing(a.stream, &capture), "attention capture");

        if (mode == tune::Mode::Disabled) {
            Choice fallback;
            if (!a.is_causal) {
                const BucketKey causal_key{bb, qb, kvb, a.h_q, a.h_kv, 1, qb};
                if (auto* hit = selected.find(causal_key, tune::Mode::Disabled)) {
                    fallback = hit->choice;
                } else {
                    fallback = heuristic(a.num_seqs, a.max_q_len, eff_kv, a.h_q, a.h_kv);
                }
            } else {
                fallback = heuristic(a.num_seqs, a.max_q_len, eff_kv, a.h_q, a.h_kv);
            }
            if (capture == CU_STREAM_CAPTURE_STATUS_NONE) {
                selected.add(group, mode, store_choice(fallback));
            }
            return fallback;
        }

        if (capture != CU_STREAM_CAPTURE_STATUS_NONE) {
            return heuristic(a.num_seqs, a.max_q_len, eff_kv, a.h_q, a.h_kv);
        }
        CUcontext current = nullptr;
        glptx_detail::check(cuCtxGetCurrent(&current), "attention context");
        glptx_detail::require(current == ctx, "Attention requires its original CUDA context");

        std::vector<Choice> cands;
        enumerate_candidates(a, eff_kv, mode, cands);
        glptx_detail::require(!cands.empty(), "No compatible attention PTX candidates");

        auto remember = [&](const Choice& ch) {
            selected.add(group, mode, store_choice(ch));
            return ch;
        };
        if (cands.size() == 1) return remember(cands.front());

        const Choice heur = heuristic(a.num_seqs, a.max_q_len, eff_kv, a.h_q, a.h_kv);
        size_t pilot = 0;
        std::vector<std::string> names;
        names.reserve(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            names.push_back(choice_label(cands[i]));
            if (cands[i] == heur) pilot = i;
        }

        auto checked_span_3d = [](int d0, uint64_t s0, int d1, uint64_t s1, size_t d2, size_t eb, size_t& out) -> bool {
            if (d0 <= 0 || d1 <= 0 || d2 == 0) return false;
            const uint64_t e0 = uint64_t(d0 - 1) * uint64_t(s0);
            const uint64_t e1 = uint64_t(d1 - 1) * uint64_t(s1);
            const uint64_t elems = e0 + e1 + uint64_t(d2);
            if (elems < e0 || elems < e1 || elems > (std::numeric_limits<size_t>::max() / eb)) return false;
            out = size_t(elems) * eb;
            return true;
        };
        auto checked_span_4d = [](int d0, uint64_t s0, int d1, uint64_t s1, int d2, uint64_t s2, size_t d3, size_t eb, size_t& out) -> bool {
            if (d0 <= 0 || d1 <= 0 || d2 <= 0 || d3 == 0) return false;
            const uint64_t e0 = uint64_t(d0 - 1) * uint64_t(s0);
            const uint64_t e1 = uint64_t(d1 - 1) * uint64_t(s1);
            const uint64_t e2 = uint64_t(d2 - 1) * uint64_t(s2);
            const uint64_t elems = e0 + e1 + e2 + uint64_t(d3);
            if (elems < e0 || elems < e1 || elems < e2 || elems > (std::numeric_limits<size_t>::max() / eb)) return false;
            out = size_t(elems) * eb;
            return true;
        };
        auto ranges_overlap = [](CUdeviceptr a0, size_t alen, CUdeviceptr b0, size_t blen) -> bool {
            if (!a0 || !b0 || alen == 0 || blen == 0) return false;
            const uint64_t a1 = uint64_t(a0) + uint64_t(alen);
            const uint64_t b1 = uint64_t(b0) + uint64_t(blen);
            return uint64_t(a0) < b1 && uint64_t(b0) < a1;
        };

        const size_t hd = size_t(head_dim);
        const size_t kv_eb = size_t(kv_elem_bytes);
        size_t q_bytes = 0, out_bytes = 0;
        const bool can_clone_q = checked_span_3d(a.total_q_tokens, a.sq_tok, a.h_q, a.sq_head, hd, sizeof(uint16_t), q_bytes);
        const bool can_clone_out = checked_span_3d(a.total_q_tokens, a.so_tok, a.h_q, a.so_head, hd, sizeof(uint16_t), out_bytes);
        const size_t active_kv_bytes = size_t(a.num_seqs) * size_t(eff_kv) * size_t(a.h_kv) * hd * 2u * kv_eb;
        const size_t po_bytes = (a.partial_o && a.max_splits > 1)
            ? size_t(a.total_q_tokens) * size_t(a.h_q) * size_t(a.max_splits) * hd * sizeof(uint16_t)
            : 0;
        const size_t plse_bytes = (a.partial_lse && a.max_splits > 1)
            ? size_t(a.total_q_tokens) * size_t(a.h_q) * size_t(a.max_splits) * sizeof(float)
            : 0;

        bool clone_kv = false;
        bool interleaved_kv = false;
        size_t kv_total_bytes = 0, k_bytes = 0, v_bytes = 0;
        CUdeviceptr kv_base = 0;
        if (a.kv_pool_blocks > 0 &&
            checked_span_4d(a.kv_pool_blocks, a.sk_blk, a.page_size, a.sk_pos, a.h_kv, a.sk_head, hd, kv_eb, k_bytes) &&
            checked_span_4d(a.kv_pool_blocks, a.sv_blk, a.page_size, a.sv_pos, a.h_kv, a.sv_head, hd, kv_eb, v_bytes)) {
            if (ranges_overlap(a.k_cache, k_bytes, a.v_cache, v_bytes)) {
                interleaved_kv = true;
                kv_base = std::min(a.k_cache, a.v_cache);
                const uint64_t kv_end = std::max(uint64_t(a.k_cache) + uint64_t(k_bytes),
                                                 uint64_t(a.v_cache) + uint64_t(v_bytes));
                kv_total_bytes = size_t(kv_end - uint64_t(kv_base));
                clone_kv = (kv_total_bytes <= (size_t(2) << 30));
            } else {
                clone_kv = (k_bytes + v_bytes <= (size_t(2) << 30));
            }
        }
        const bool out_aliases_inputs =
            can_clone_out &&
            ((can_clone_q && ranges_overlap(a.out, out_bytes, a.q, q_bytes)) ||
             (k_bytes && ranges_overlap(a.out, out_bytes, a.k_cache, k_bytes)) ||
             (v_bytes && ranges_overlap(a.out, out_bytes, a.v_cache, v_bytes)));
        const bool clone_q = can_clone_q && !out_aliases_inputs && (q_bytes <= (size_t(2) << 30));
        const bool clone_out = can_clone_out && !out_aliases_inputs && (out_bytes <= (size_t(2) << 30));
        if (out_aliases_inputs) clone_kv = false;

        const size_t copy_budget = size_t(tuner.options->l2_bytes) / 4u;
        tune::Inputs inputs{(clone_q ? q_bytes : 0u) + active_kv_bytes,
                            (clone_out ? out_bytes : 0u) + po_bytes + plse_bytes, copy_budget};
        inputs.measure_reuse = false;

        const size_t best = tuner.measure(
            group, a.max_q_len, names, mode, a.stream, inputs, pilot,
            [&](tune::Layer& layer) {
                auto data = a;
                if (clone_q) data.q = layer.buffer(a.q, q_bytes, true);
                if (clone_kv) {
                    if (interleaved_kv) {
                        const CUdeviceptr cloned = layer.buffer(kv_base, kv_total_bytes, true);
                        data.k_cache = cloned + (a.k_cache - kv_base);
                        data.v_cache = cloned + (a.v_cache - kv_base);
                    } else {
                        data.k_cache = layer.buffer(a.k_cache, k_bytes, true);
                        data.v_cache = layer.buffer(a.v_cache, v_bytes, true);
                    }
                }
                if (layer.full) {
                    if (clone_out) data.out = layer.buffer(a.out, out_bytes, false);
                    if (po_bytes) data.partial_o = layer.buffer(a.partial_o, po_bytes, false);
                    if (plse_bytes) data.partial_lse = layer.buffer(a.partial_lse, plse_bytes, false);
                }
                return data;
            },
            [&](size_t i, CUstream cap_stream, const glptx_attn_args& data) {
                auto call = data;
                call.stream = cap_stream;
                return launch_choice(call, cands[i]);
            });
        return remember(cands[best]);
    }

    CUresult launch(const glptx_attn_args& a) const {
        if (a.num_seqs <= 0 || a.total_q_tokens <= 0 || a.max_q_len <= 0 || a.max_kv_len <= 0 ||
            a.h_q <= 0 || a.h_kv <= 0 || (a.h_q % a.h_kv) != 0 ||
            a.page_size < 16 || (a.page_size & (a.page_size - 1)) != 0 ||
            !a.q || !a.k_cache || !a.v_cache || !a.out ||
            !a.cu_seqlens_q || !a.seq_lens || !a.block_table) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const int eff_kv = (a.window_size > 0)
            ? std::min(a.max_kv_len, a.window_size)
            : a.max_kv_len;

        glptx_detail::attn::Choice ch;
        if (a.force_kernel >= 0 && a.force_kernel < int(kernels.size())) {
            ch.kernel = a.force_kernel;
            ch.splits = (a.force_splits > 0) ? a.force_splits : 1;
            ch.reduce = a.force_reduce;
        } else {
            ch = resolve_choice(a, eff_kv);
            if (a.force_splits > 0) ch.splits = a.force_splits;
            if (a.force_reduce >= 0) ch.reduce = a.force_reduce;
        }
        return launch_choice(a, ch);
    }
};

namespace glptx_detail {
inline std::unique_ptr<glptx_attn> open_attention_manifest(
        const char* manifest_path, const char* autotune_mode = nullptr, bool retune = false) {
    require(manifest_path && *manifest_path, "Missing attention manifest path");
    fs::path path(manifest_path);
    json doc = read_json_file(path);
    require(doc.at("schema") == 1 && doc.at("kernel_type") == "attention",
            "Invalid attention manifest schema");
    const std::string target = doc.at("target").get<std::string>();

    CUcontext ctx = nullptr;
    check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
    require(ctx != nullptr, "No current CUDA context");
    CUdevice dev = 0;
    check(cuCtxGetDevice(&dev), "cuCtxGetDevice");
    const auto& info = device_info(dev);
    const fs::path abs_path = fs::absolute(path);
    check_architecture(abs_path.parent_path().parent_path(), info);
    require(target == info.target,
            "Attention manifest target mismatch: expected " + info.target + ", got " + target);

    auto opts = std::make_shared<tune::Options>(tune::mode(autotune_mode));
    opts->device = dev;
    opts->l2_bytes = info.l2_bytes;

    auto out = std::make_unique<glptx_attn>(std::move(opts), retune);
    out->ctx = ctx;
    out->sm_count = info.sms;
    out->head_dim = doc.at("head_dim").get<int>();
    require(out->head_dim > 0 && (out->head_dim % 16) == 0, "Invalid attention head_dim in manifest");
    const std::string kv_dtype = doc.value("kv_dtype", std::string("bf16"));
    if (kv_dtype == "fp8_e4m3") {
        out->kv_elem_bytes = 1;
    } else if (kv_dtype == "bf16") {
        out->kv_elem_bytes = 2;
    } else {
        throw std::runtime_error("Unsupported attention manifest kv_dtype: " + kv_dtype);
    }
    auto check_buckets = [](const std::vector<int>& bs, const char* name) {
        require(!bs.empty(), std::string("Empty attention bucket list: ") + name);
        for (int val : bs) require(val > 0, std::string("Non-positive attention bucket in ") + name);
    };
    out->b_buckets = doc.at("b_buckets").get<std::vector<int>>();
    out->q_buckets = doc.at("q_buckets").get<std::vector<int>>();
    out->kv_buckets = doc.at("kv_buckets").get<std::vector<int>>();
    check_buckets(out->b_buckets, "b_buckets");
    check_buckets(out->q_buckets, "q_buckets");
    check_buckets(out->kv_buckets, "kv_buckets");

    const fs::path dir = abs_path.parent_path();
    bool has_m16_decode = false;
    for (const auto& v : doc.at("variants")) {
        const std::string role = v.at("role").get<std::string>();
        if (role == "decode" && v.value("block_m", 0) >= 16) has_m16_decode = true;
    }
    for (const auto& v : doc.at("variants")) {
        const std::string role = v.at("role").get<std::string>();
        if (role.rfind("reduce_c", 0) == 0) {
            glptx_detail::attn::ReducerEntry re;
            re.name = role.substr(7);
            const int dc = v.value("dim_chunks", std::stoi(role.substr(8)));
            require(dc >= 1 && dc <= 64, "Invalid attention reducer dim_chunks");
            re.dim_chunks = uint32_t(dc);
            auto psizes = glptx_detail::attn::expected_attn_param_sizes(true, false, false, out->kv_elem_bytes);
            re.lf = glptx_detail::attn::load_ptx_func(dir, v, target, psizes);
            out->reducers.push_back(std::move(re));
        } else {
            require(role == "prefill" || role == "verify" || role == "decode",
                    "Unknown attention variant role: " + role);
            glptx_detail::attn::KernelEntry ke;
            ke.file = v.at("file").get<std::string>();
            ke.role = role;
            ke.block_m = v.at("block_m").get<int>();
            ke.block_n = v.at("block_n").get<int>();
            ke.max_ht = v.value("max_ht", std::min(ke.block_m, 16));
            ke.split_k = v.value("split_k", role == "verify" || role == "decode");
            ke.has_nq = v.value("has_nq", role == "prefill" || role == "verify");
            ke.max_g = v.value("max_g", (role == "decode" && ke.block_m == 8 && has_m16_decode) ? 8 : 0);
            require(ke.block_m > 0 && ke.block_n > 0 && ke.max_ht > 0 &&
                    (ke.max_ht & (ke.max_ht - 1)) == 0 && (ke.block_m % ke.max_ht) == 0 && ke.max_g >= 0,
                    "Invalid attention tile constraints in manifest for " + ke.file);
            auto psizes = glptx_detail::attn::expected_attn_param_sizes(
                false, ke.split_k, ke.has_nq, out->kv_elem_bytes);
            ke.lf = glptx_detail::attn::load_ptx_func(dir, v, target, psizes);
            out->kernels.push_back(std::move(ke));
        }
    }
    require(!out->kernels.empty(), "Missing attention kernels in manifest");
    require(!out->reducers.empty(), "Missing attention split-K reducer in manifest");

    if (!retune && doc.contains("autotuned_shapes")) {
        const json* exact_prof = nullptr;
        const json* sm_prof = nullptr;
        for (const auto& prof : doc.at("autotuned_shapes")) {
            bool dev_match = false;
            if (prof.contains("device") && prof.at("device").is_array()) {
                for (const auto& d : prof.at("device")) {
                    if (d.get<std::string>() == info.name) { dev_match = true; break; }
                }
            }
            if (dev_match) {
                exact_prof = &prof;
            } else if (prof.contains("sm_count") && prof.at("sm_count").get<int>() == info.sms) {
                sm_prof = &prof;
            }
        }
        const json* chosen_prof = exact_prof ? exact_prof : sm_prof;
        if (chosen_prof) {
            for (auto& [kstr, val] : chosen_prof->at("shapes").items()) {
                glptx_detail::attn::BucketKey bk{};
                if (!glptx_detail::attn::parse_bucket_key(kstr, bk)) continue;
                glptx_detail::attn::Choice ch;
                ch.kernel = out->find_kernel(val.at("kernel").get<std::string>());
                ch.splits = val.value("splits", 1);
                if (val.contains("reduce")) {
                    ch.reduce = out->find_reducer(val.at("reduce").get<std::string>());
                }
                auto* entry = out->store_choice(ch);
                out->selected.add(bk, tune::Mode::Disabled, entry);
                out->selected.add(bk, tune::Mode::Max, entry);
            }
        }
    }
    return out;
}

} // namespace glptx_detail
