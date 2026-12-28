// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace glptx_detail {
namespace attn {

enum KernelId : int {
    K_PREFILL_M128N32 = 0,
    K_PREFILL_M64N64  = 1,
    K_VERIFY_M128N32  = 2,
    K_DECODE_M16      = 3,
    K_DECODE_GQA8     = 4,
    K_COUNT           = 5,
};

struct KernelSpec {
    const char* name;
    int block_m, block_n, max_ht;
    bool split_k, has_nq;
};

static constexpr KernelSpec kSpecs[K_COUNT] = {
    {"attn_prefill_m128n32_w4.ptx", 128, 32, 16, false, true},
    {"attn_prefill_m64n64_w4.ptx",   64, 64, 16, false, true},
    {"attn_verify_m128n32_w4.ptx",  128, 32, 16, true,  true},
    {"attn_decode_m16_w4.ptx",       16, 16, 16, true,  false},
    {"attn_decode_gqa8_w4.ptx",       8, 16,  8, true,  false},
};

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
    int kernel = K_DECODE_M16;
    int splits = 1;
    int reduce = -1;  // -1 = auto, 0 = c1, 1 = c2

    bool operator==(const Choice& o) const noexcept {
        return kernel == o.kernel && splits == o.splits && reduce == o.reduce;
    }

    std::string label() const {
        std::string s = std::string(kSpecs[kernel].name) + "@sp=" + std::to_string(splits);
        if (splits > 1) {
            s += (reduce == 1) ? "@c2" : "@c1";
        }
        return s;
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

inline int kernel_id_from_file(const std::string& file) {
    for (int i = 0; i < K_COUNT; ++i) {
        if (file == kSpecs[i].name) return i;
    }
    throw std::runtime_error("Unknown attention PTX kernel: " + file);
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

inline LoadedFunc load_ptx_func(const fs::path& dir, const json& v, const std::string& target) {
    const std::string filename = v.at("file").get<std::string>();
    require(fs::path(filename) == fs::path(filename).filename(), "Expected local attention PTX filename");
    const std::string entry = v.at("entry").get<std::string>();
    const std::string expected_sha = v.at("body_sha256").get<std::string>();
    const unsigned threads = launch_size(v.at("threads"));
    const unsigned shared = launch_size(v.at("shared_bytes"));

    const std::string text = read_file(dir / filename);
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
    st = cuModuleGetFunction(&lf.func, lf.module, entry.c_str());
    if (st != CUDA_SUCCESS) {
        lf.destroy();
        check(st, ("cuModuleGetFunction " + entry).c_str());
    }
    if (shared > 0) {
        st = cuFuncSetAttribute(lf.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(shared));
        if (st != CUDA_SUCCESS) {
            lf.destroy();
            check(st, ("cuFuncSetAttribute shared " + entry).c_str());
        }
    }
    return lf;
}

} // namespace attn
} // namespace glptx_detail

struct glptx_attn {
    CUcontext ctx = nullptr;
    int sm_count = 0;
    bool retune = false;
    std::shared_ptr<tune::Options> options;
    mutable tune::Tuner tuner;
    std::array<glptx_detail::attn::LoadedFunc, glptx_detail::attn::K_COUNT> kernels{};
    std::array<glptx_detail::attn::LoadedFunc, 2> reducers{};  // 0 = c1, 1 = c2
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
        for (auto& k : kernels) k.destroy();
        for (auto& r : reducers) r.destroy();
        if (switched) {
            CUcontext dummy = nullptr;
            cuCtxPopCurrent(&dummy);
        }
    }

    glptx_detail::attn::ChoiceEntry* store_choice(const glptx_detail::attn::Choice& ch) const {
        owned_choices.push_back(glptx_detail::attn::ChoiceEntry{ch});
        return &owned_choices.back();
    }

    glptx_detail::attn::Choice heuristic(int num_seqs, int max_q, int eff_kv, int h_q, int h_kv) const noexcept {
        using namespace glptx_detail::attn;
        const int G = h_q / h_kv;
        if (max_q > 32) {
            const int ht = choose_ht(G, max_q, 16);
            const int bq_128 = 128 / ht;
            const int hg = (G + ht - 1) / ht;
            const int nq_128 = (max_q + bq_128 - 1) / bq_128;
            const int64_t ctas_128 = int64_t(num_seqs) * h_kv * hg * nq_128;
            return {ctas_128 <= int64_t(sm_count) * 4 ? K_PREFILL_M64N64 : K_PREFILL_M128N32, 1, -1};
        }
        int kid, min_tiles, max_sp;
        if (max_q == 1) {
            kid = (G <= 8) ? K_DECODE_GQA8 : K_DECODE_M16;
            min_tiles = (eff_kv <= 4096) ? 8 : 4;
            max_sp = 64;
        } else {
            kid = K_VERIFY_M128N32;
            min_tiles = 2;
            max_sp = 94;
        }
        const auto& spc = kSpecs[kid];
        const int ht = choose_ht(G, max_q, spc.max_ht);
        const int bq = spc.block_m / ht;
        const int hg = (G + ht - 1) / ht;
        const int nq = (max_q + bq - 1) / bq;
        const int base_ctas = std::max(1, num_seqs * h_kv * hg * nq);
        const int total_tiles = std::max(1, (eff_kv + spc.block_n - 1) / spc.block_n);
        const int max_useful = std::min(max_sp, std::max(1, total_tiles / min_tiles));
        int splits = 1;
        if (max_useful > 1 && base_ctas < 2 * sm_count) {
            splits = std::max(1, std::min((2 * sm_count) / base_ctas, max_useful));
        }
        const int red = (splits > 1) ? ((int64_t(num_seqs) * max_q * h_q <= 128) ? 1 : 0) : -1;
        return {kid, splits, red};
    }

    void enumerate_candidates(const glptx_attn_args& a, int eff_kv, tune::Mode mode,
                              std::vector<glptx_detail::attn::Choice>& out) const {
        using namespace glptx_detail::attn;
        const int G = a.h_q / a.h_kv;
        const bool can_split = (a.partial_o != 0 && a.partial_lse != 0 && a.max_splits > 1);
        const int sp_cap = can_split ? std::min(a.max_splits, 94) : 1;
        const int default_red = (int64_t(a.total_q_tokens) * a.h_q <= 128) ? 1 : 0;
        const bool try_both_red = (mode == tune::Mode::Max) && (int64_t(a.total_q_tokens) * a.h_q <= 512);

        auto add_unique = [&](Choice c) {
            if (c.splits <= 1) { c.splits = 1; c.reduce = -1; }
            for (const auto& existing : out) {
                if (existing == c) return;
            }
            out.push_back(c);
        };

        auto add_split_sweeps = [&](int kid, int min_tiles_per_split) {
            const auto& spc = kSpecs[kid];
            const int ht = choose_ht(G, a.max_q_len, spc.max_ht);
            const int bq = spc.block_m / ht;
            const int hg = (G + ht - 1) / ht;
            const int nq = (a.max_q_len + bq - 1) / bq;
            const int base_ctas = std::max(1, a.num_seqs * a.h_kv * hg * nq);
            const int total_tiles = std::max(1, (eff_kv + spc.block_n - 1) / spc.block_n);
            const int max_useful = std::min(sp_cap, std::max(1, total_tiles / std::max(1, min_tiles_per_split)));

            std::vector<int> sp_list;
            if (mode == tune::Mode::Max) {
                static constexpr int kMaxSplits[] = {1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 14, 16, 20, 24, 32, 48, 64, 94};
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
                if (s <= 1) {
                    add_unique({kid, 1, -1});
                } else if (try_both_red) {
                    add_unique({kid, s, 0});
                    add_unique({kid, s, 1});
                } else {
                    add_unique({kid, s, default_red});
                }
            }
        };

        if (a.max_q_len > 32) {
            add_unique({K_PREFILL_M128N32, 1, -1});
            add_unique({K_PREFILL_M64N64, 1, -1});
            return;
        }
        if (a.max_q_len == 1) {
            add_split_sweeps(K_DECODE_M16, 2);
            if (G <= 8) add_split_sweeps(K_DECODE_GQA8, 2);
            return;
        }
        // 2 <= max_q_len <= 32 (DFlash verify, drafter, small prefill)
        add_split_sweeps(K_VERIFY_M128N32, 1);
        add_split_sweeps(K_DECODE_M16, 2);
        add_unique({K_PREFILL_M64N64, 1, -1});
        add_unique({K_PREFILL_M128N32, 1, -1});
    }

    CUresult launch_choice(const glptx_attn_args& a, glptx_detail::attn::Choice ch) const {
        using namespace glptx_detail::attn;
        const int G = a.h_q / a.h_kv;
        if (ch.kernel == K_DECODE_GQA8 && G > 8) ch.kernel = K_DECODE_M16;

        const auto& spec = kSpecs[ch.kernel];
        const auto& lf = kernels[ch.kernel];
        if (!lf.func) return CUDA_ERROR_NOT_FOUND;

        int splits = spec.split_k ? std::max(1, ch.splits) : 1;
        if (splits > 1) {
            if (!a.partial_o || !a.partial_lse || a.max_splits <= 1) {
                splits = 1;
            } else if (splits > a.max_splits) {
                splits = a.max_splits;
            }
        }

        const uint32_t ht = uint32_t(choose_ht(G, a.max_q_len, spec.max_ht));
        const uint32_t bq = uint32_t(spec.block_m) / ht;
        const uint32_t hg = uint32_t((G + int(ht) - 1) / int(ht));
        const uint32_t nq = uint32_t((a.max_q_len + int(bq) - 1) / int(bq));
        const uint32_t page_shift = uint32_t(__builtin_ctz(uint32_t(a.page_size)));
        const uint32_t page_mask = uint32_t(a.page_size - 1);
        const uint32_t u_hq = uint32_t(a.h_q);
        const uint32_t u_max_sp = uint32_t(std::max(1, a.max_splits));
        const uint32_t u_G = uint32_t(G);
        int win = a.window_size;
        int causal = a.is_causal ? 1 : 0;
        float scale = a.scale_log2e;

        CUdeviceptr q = a.q, k = a.k_cache, v = a.v_cache, o = a.out;
        CUdeviceptr po = a.partial_o, plse = a.partial_lse;
        CUdeviceptr cuq = a.cu_seqlens_q, sl = a.seq_lens, bt = a.block_table;
        uint64_t sqt = a.sq_tok, sqh = a.sq_head, sot = a.so_tok, soh = a.so_head;
        uint64_t skb = a.sk_blk, skp = a.sk_pos, skh = a.sk_head;
        uint64_t svb = a.sv_blk, svp = a.sv_pos, svh = a.sv_head;
        uint64_t sbt = a.sbt_seq;

        if (!spec.split_k) {
            void* params[] = {
                &q, &k, &v, &o, &cuq, &sl, &bt,
                &scale, &win, &causal,
                &sqt, &sqh, &sot, &soh,
                &skb, &skp, &skh, &svb, &svp, &svh, &sbt,
                const_cast<uint32_t*>(&nq), const_cast<uint32_t*>(&u_G),
                const_cast<uint32_t*>(&ht), const_cast<uint32_t*>(&hg),
                const_cast<uint32_t*>(&page_shift), const_cast<uint32_t*>(&page_mask),
            };
            return cuLaunchKernel(lf.func,
                                  uint32_t(a.h_kv) * hg, nq, uint32_t(a.num_seqs),
                                  lf.threads, 1, 1, lf.shared_bytes, a.stream, params, nullptr);
        }

        void* params[32];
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

        const int red_id = (ch.reduce == 0 || ch.reduce == 1)
            ? ch.reduce
            : ((int64_t(a.total_q_tokens) * a.h_q <= 128) ? 1 : 0);
        const uint32_t dc = (red_id == 1) ? 2u : 1u;
        const auto& rf = reducers[red_id];
        void* rparams[] = {
            &po, &plse, &o, &sot, &soh,
            const_cast<uint32_t*>(&u_hq), &splits, const_cast<uint32_t*>(&u_max_sp),
        };
        return cuLaunchKernel(rf.func,
                              uint32_t(a.total_q_tokens), u_hq, dc,
                              rf.threads, 1, 1, rf.shared_bytes, a.stream, rparams, nullptr);
    }

    glptx_detail::attn::Choice resolve_choice(const glptx_attn_args& a, int eff_kv) const {
        using namespace glptx_detail::attn;
        const int bb = snap_bucket(a.num_seqs, b_buckets);
        const int qb = snap_bucket(a.max_q_len, q_buckets);
        const int kvb = snap_bucket(eff_kv, kv_buckets);
        const BucketKey group{bb, qb, kvb, a.h_q, a.h_kv, a.is_causal ? 1 : 0, qb};
        const auto mode = tuner.options->policy.load();

        // Lock-free fast path (serves manifest winners and previously tuned shapes).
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
            names.push_back(cands[i].label());
            if (cands[i] == heur) pilot = i;
        }

        const size_t q_bytes = size_t(a.total_q_tokens) * size_t(a.sq_tok) * sizeof(uint16_t);
        const size_t out_bytes = size_t(a.total_q_tokens) * size_t(a.so_tok) * sizeof(uint16_t);
        const size_t active_kv_bytes = size_t(a.num_seqs) * size_t(eff_kv) * size_t(a.h_kv) * 128u * 4u;
        const size_t po_bytes = (a.partial_o && a.max_splits > 1)
            ? size_t(a.total_q_tokens) * size_t(a.h_q) * size_t(a.max_splits) * 128u * sizeof(uint16_t)
            : 0;
        const size_t plse_bytes = (a.partial_lse && a.max_splits > 1)
            ? size_t(a.total_q_tokens) * size_t(a.h_q) * size_t(a.max_splits) * sizeof(float)
            : 0;

        // Detect whether K/V caches can be cleanly cloned per layer (up to 2 GiB per layer).
        bool clone_kv = false;
        bool interleaved_kv = false;
        size_t kv_total_bytes = 0, k_bytes = 0, v_bytes = 0;
        if (a.kv_pool_blocks > 0 && a.sk_blk > 0 && a.sv_blk > 0) {
            const uint64_t diff = (a.v_cache >= a.k_cache) ? (a.v_cache - a.k_cache) : (a.k_cache - a.v_cache);
            if (a.sk_blk == a.sv_blk && diff > 0 && diff < a.sk_blk * sizeof(uint16_t)) {
                interleaved_kv = true;
                kv_total_bytes = size_t(a.kv_pool_blocks) * size_t(a.sk_blk) * sizeof(uint16_t);
                clone_kv = (kv_total_bytes <= (size_t(2) << 30));
            } else {
                k_bytes = size_t(a.kv_pool_blocks) * size_t(a.sk_blk) * sizeof(uint16_t);
                v_bytes = size_t(a.kv_pool_blocks) * size_t(a.sv_blk) * sizeof(uint16_t);
                clone_kv = (k_bytes + v_bytes <= (size_t(2) << 30));
            }
        }

        const size_t copy_budget = size_t(tuner.options->l2_bytes) / 4u;
        tune::Inputs inputs{q_bytes + active_kv_bytes, out_bytes + po_bytes + plse_bytes, copy_budget};
        inputs.measure_reuse = false;

        const size_t best = tuner.measure(
            group, a.max_q_len, names, mode, a.stream, inputs, pilot,
            [&](tune::Layer& layer) {
                auto data = a;
                data.q = layer.buffer(a.q, q_bytes, true);
                if (clone_kv) {
                    if (interleaved_kv) {
                        const CUdeviceptr base = std::min(a.k_cache, a.v_cache);
                        const CUdeviceptr cloned = layer.buffer(base, kv_total_bytes, true);
                        data.k_cache = cloned + (a.k_cache - base);
                        data.v_cache = cloned + (a.v_cache - base);
                    } else {
                        data.k_cache = layer.buffer(a.k_cache, k_bytes, true);
                        data.v_cache = layer.buffer(a.v_cache, v_bytes, true);
                    }
                }
                if (layer.full) {
                    data.out = layer.buffer(a.out, out_bytes, false);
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
        if (a.force_kernel >= 0 && a.force_kernel < glptx_detail::attn::K_COUNT) {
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
    json doc = json::parse(read_file(path));
    require(doc.at("schema") == 1 && doc.at("kernel_type") == "attention",
            "Invalid attention manifest schema");
    const std::string target = doc.at("target").get<std::string>();

    CUcontext ctx = nullptr;
    check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
    require(ctx != nullptr, "No current CUDA context");
    CUdevice dev = 0;
    check(cuCtxGetDevice(&dev), "cuCtxGetDevice");
    const auto& info = device_info(dev);

    auto opts = std::make_shared<tune::Options>(tune::mode(autotune_mode));
    opts->device = dev;
    opts->l2_bytes = info.l2_bytes;

    auto out = std::make_unique<glptx_attn>(std::move(opts), retune);
    out->ctx = ctx;
    out->sm_count = info.sms;
    out->b_buckets = doc.at("b_buckets").get<std::vector<int>>();
    out->q_buckets = doc.at("q_buckets").get<std::vector<int>>();
    out->kv_buckets = doc.at("kv_buckets").get<std::vector<int>>();

    const fs::path dir = path.parent_path();
    for (const auto& v : doc.at("variants")) {
        const std::string role = v.at("role").get<std::string>();
        if (role == "reduce_c1") {
            out->reducers[0] = glptx_detail::attn::load_ptx_func(dir, v, target);
        } else if (role == "reduce_c2") {
            out->reducers[1] = glptx_detail::attn::load_ptx_func(dir, v, target);
        } else {
            const int kid = glptx_detail::attn::kernel_id_from_file(v.at("file").get<std::string>());
            out->kernels[kid] = glptx_detail::attn::load_ptx_func(dir, v, target);
        }
    }
    for (int i = 0; i < glptx_detail::attn::K_COUNT; ++i)
        require(out->kernels[i].func != nullptr, std::string("Missing attention kernel ") + glptx_detail::attn::kSpecs[i].name);
    require(out->reducers[0].func && out->reducers[1].func, "Missing attention split-K reducer");

    if (!retune && doc.contains("autotuned_shapes")) {
        for (const auto& prof : doc.at("autotuned_shapes")) {
            bool dev_match = false;
            if (prof.contains("device") && prof.at("device").is_array()) {
                for (const auto& d : prof.at("device")) {
                    if (d.get<std::string>() == info.name) { dev_match = true; break; }
                }
            }
            if (!dev_match && prof.contains("sm_count") && prof.at("sm_count").get<int>() == info.sms) {
                dev_match = true;
            }
            if (!dev_match) continue;
            for (auto& [kstr, val] : prof.at("shapes").items()) {
                glptx_detail::attn::BucketKey bk{};
                if (!glptx_detail::attn::parse_bucket_key(kstr, bk)) continue;
                glptx_detail::attn::Choice ch;
                ch.kernel = glptx_detail::attn::kernel_id_from_file(val.at("kernel").get<std::string>());
                ch.splits = val.value("splits", 1);
                if (val.contains("reduce")) {
                    const std::string rs = val.at("reduce").get<std::string>();
                    ch.reduce = (rs == "c2") ? 1 : (rs == "c1" ? 0 : -1);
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
