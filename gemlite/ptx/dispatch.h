// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

// A bucket selects one kernel. Every pending shape needs its own exact
// grid and tensor maps, even if another shape wins the race to measure.
struct DenseWarmup {
    struct Decision {
        std::mutex mutex;
        std::shared_ptr<const Kernel> winner;
        std::vector<std::shared_ptr<const Kernel>> kernels;
        std::vector<std::weak_ptr<DenseWarmup>> pending;
    };
    const KernelInfo info;
    std::shared_ptr<Decision> decision;
    std::shared_ptr<tune::Tuner> tuner;
    tune::Mode mode;
    std::vector<glptx_plan> candidates;
    std::optional<glptx_plan> selected;
    std::atomic<bool> ready{false};

    DenseWarmup(const KernelInfo& info, std::shared_ptr<Decision> decision,
                std::shared_ptr<tune::Tuner> tuner, tune::Mode mode)
        : info(info), decision(std::move(decision)), tuner(std::move(tuner)), mode(mode) {}

    void select(size_t index) {
        selected.emplace(std::move(candidates[index]));
        std::vector<glptx_plan>().swap(candidates);
        ready.store(true, std::memory_order_release);
    }

    const glptx_plan* measure(int bucket_m, const glptx_buffers& b, CUstream stream, CUdeviceptr scratch);
};

const glptx_plan* glptx_plan::resolved() const {
    if (!warmup) return this;
    return warmup->ready.load(std::memory_order_acquire) ? &*warmup->selected : nullptr;
}

const KernelInfo& glptx_plan::info() const {
    return warmup ? warmup->info : static_cast<const KernelInfo&>(*kernel);
}

// Packing can precede tuning. Hold a reference through the launch even
// if another thread finishes selection at the same time.
std::shared_ptr<const Kernel> glptx_plan::packer() const {
    if (const auto* plan = resolved()) return plan->kernel;
    auto& choice = *warmup->decision;
    std::lock_guard<std::mutex> guard(choice.mutex);
    return choice.winner ? choice.winner : choice.kernels.front();
}

struct glptx_dispatch {
    // Hot lookups always return a plan for the actual shape.
    // Only the borrowed C API pins plans until close. Owned plans live with
    // their callers, independently of the measured kernel choices.
    Selections<ShapeDense, const glptx_plan> pinned;
    using Choices = std::unordered_map<ShapeDense, std::shared_ptr<DenseWarmup::Decision>, ShapeDenseHash>;
    Choices fast, full;
    const bool retune;
    tune::Buckets buckets;
    std::mutex mutex;
    std::deque<glptx_plan> borrowed;
    fs::path path;
    CUcontext ctx;
    std::string target;
    Operation op;
    std::string weight_layout;
    json manifest;
    const json* profile = nullptr;
    int sms = 0;
    std::string device_name;
    fs::path quant_dir;
    json quant_manifest;
    const json* quant_profile = nullptr;
    const QuantFactory* quantizer = nullptr;
    std::vector<Variant> variants;
    std::unordered_map<ShapeDense, const Variant*, ShapeDenseHash> exact;
    std::shared_ptr<tune::Options> options;
    std::shared_ptr<tune::Tuner> tuner;

    // A fixed route must stay resident for captured graphs after an owned
    // plan is released. A measured route is pinned by its bucket decision.
    struct CachedKernel {
        std::weak_ptr<const Kernel> loaded;
        std::shared_ptr<const Kernel> fixed;
    };
    std::unordered_map<const Variant*, CachedKernel> kernels;

    std::shared_ptr<const Kernel> load_kernel(const Variant* v, ShapeDense s, bool cached_only = false,
                                              bool candidate = false) {
        auto& slot = kernels[v];
        auto kernel = slot.loaded.lock();
        if (!kernel) {
            require(!cached_only, "Warm up this PTX kernel before CUDA graph capture");
            auto a = read_artifact(path, v ? &v->meta : nullptr, target, op, s.m, s.n, s.k);
            kernel = std::make_shared<Kernel>(a, ctx, op, sms);
            slot.loaded = kernel;
        }
        if (!candidate) slot.fixed = kernel;
        if (!v)
            require(kernel->constraints.supports(s, sms), "Incompatible direct PTX shape");
        return kernel;
    }
    bool use_fast(const json& item, int m) const {
        if (!profile || !profile->contains("fast_m_ranges")) return true;
        const auto& ranges = profile->at("fast_m_ranges");
        require(ranges.is_object(), "Invalid fast tuning ranges");
        auto it = ranges.find(item.at("file").get_ref<const std::string&>());
        return it == ranges.end() || in_range(*it, m);
    }

    explicit glptx_dispatch(const char* filename, const char* requested = nullptr, const char* mode = nullptr,
                            bool retune = false, bool ordered = false)
        : retune(retune), path(fs::absolute(filename)), options(std::make_shared<tune::Options>(tune::mode(mode))),
          tuner(std::make_shared<tune::Tuner>(options)) {
        CUdevice device;
        check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
        require(ctx != nullptr, "Load PTX with a current CUDA context");
        check(cuCtxGetDevice(&device), "cuCtxGetDevice");
        const auto& info = device_info(device);
        target = info.target;
        sms = info.sms;
        device_name = info.name;
        options->device = device;
        options->l2_bytes = info.l2_bytes;
        // Bundled paths are checked even for direct C callers and raw PTX.
        // Standalone exports outside an architecture tree retain their own target checks.
        const auto arch = path.parent_path().parent_path();
        if (arch.filename().string().rfind("sm_", 0) == 0)
            check_architecture(arch, info);
        if (path.extension() == ".ptx") {
            const auto text = read_file(path);
            require(text.compare(0, 15, "// gemlite_ptx ") == 0, "Missing GemLite PTX header");
            const auto nl = text.find('\n');
            require(nl != std::string::npos, "Missing GemLite PTX header");
            auto h = parse_json(text.substr(15, nl - 15));
            op.name = h.at("operation").get<std::string>();
            weight_layout = h.at("layout").get<std::string>();
            require(!requested || op.name == requested, "Incompatible direct PTX operation");
            const auto& launch = h.at("launch");
            require(launch.contains("abi") || op.name == legacy_operation, "Unknown legacy PTX operation");
            op.format = &dense_layout(launch.value("abi", nv::linear.abi), weight_layout);
            return;
        }
        require(path.extension() == ".json", "Expected manifest JSON or PTX");
        manifest = read_json_file(path);
        require(manifest.at("schema") == 1, "Unknown manifest schema");
        if (manifest.value("kernel_type", "") == "activation_quant") {
            require(!ordered, "Ordered GEMM requires a dense manifest");
            quant_dir = path.parent_path();
            select_quantizer(manifest, requested);
            require(quant_profile, "No compatible activation quantization profile");
            return;
        }
        op.select(manifest, requested, target);
        if (!retune) buckets.load(manifest);
        const auto& entries = manifest.at("variants");
        require(entries.is_array(), "Invalid PTX variants");
        weight_layout = op.format->layout;
        profile = dispatch_profile(manifest, op, device_name, target);
        // Filter once, before indexing exact shapes, bucketing or timing a miss.
        std::set<std::string> allowed;
        if (ordered) {
            require(profile && profile->contains("ordered_k"), "Missing ordered K profile for this operation");
            profile = &profile->at("ordered_k");
            allowed = profile->at("files").get<std::set<std::string>>();
            require(!allowed.empty(), "Empty ordered K profile");
        }
        std::set<std::string> unavailable;
        for (const auto& v : entries) {
            if (v.at("target") != target || v.at("operation") != op.name) continue;
            if (v.at("layout") != weight_layout) {
                require(manifest.contains("weight_layout"), "Mixed PTX layouts require weight_layout");
                continue;
            }
            if (ordered && !allowed.count(v.at("file").get_ref<const std::string&>())) continue;
            if (v.contains("shared_bytes") && launch_size(v.at("shared_bytes")) > unsigned(info.max_shared)) {
                unavailable.insert(v.at("file").get<std::string>());
                continue;
            }
            variants.emplace_back(v, *op.format);
        }
        const auto& spec = manifest.contains("operations") ? manifest.at("operations").at(op.name) : manifest;
        if (spec.contains("activation_bundle")) {
            const auto& bundle = spec.at("activation_bundle").get_ref<const std::string&>();
            require(!bundle.empty() && bundle.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") ==
                    std::string::npos, "Expected a sibling activation bundle name");
            quant_dir = path.parent_path().parent_path() / bundle;
            // Dense-only installations can run with prequantized inputs.
            if (fs::exists(quant_dir)) {
                quant_manifest = read_json_file(quant_dir / "manifest.json");
                require(quant_manifest.at("schema") == 1 && quant_manifest.at("kernel_type") == "activation_quant",
                        "Invalid activation bundle manifest");
                select_quantizer(quant_manifest);
            }
        } else if (manifest.contains("dispatch_profiles")) {
            // Earlier schema-1 manifests embedded the activation profile.
            quant_dir = path.parent_path() / "activation";
            select_quantizer(manifest, "fp16_bf16_to_nvfp4");
        }
        if (!profile || retune) return;
        for (const auto* group : tuned_groups(*profile, device_name)) {
            exact.reserve(exact.size() + group->size());
            for (auto it = group->begin(); it != group->end(); ++it) {
                const auto s = parse_dense_shape(*op.format, it.key());
                if (unavailable.count(it.value().get_ref<const std::string&>())) continue;
                const auto* v = candidate(it.value(), s, 0);
                require(v, "Unknown or incompatible autotuned_shapes target for " + it.key());
                require(exact.emplace(s, v).second, "Duplicate autotuned_shapes key: " + it.key());
            }
        }
        // A worker-limited route may be unavailable on a smaller partition.
        for (auto it = exact.begin(); it != exact.end(); ) {
            if (!it->second->constraints.supports(it->first, sms)) it = exact.erase(it);
            else ++it;
        }
    }

    void select_quantizer(const json& doc, const char* requested = nullptr) {
        const std::string name = requested ? std::string(requested) : doc.at("default_operation").get<std::string>();
        const auto& profiles = doc.at("dispatch_profiles");
        require(profiles.is_array(), "Invalid activation profiles");
        for (const auto& row : profiles) {
            if (row.value("kernel_type", "") != "activation_quant" || row.value("operation", "") != name ||
                row.at("target") != target || !profile_matches(row, device_name)) continue;
            if (op.format) {
                // Legacy profiles name one consumer. A shared activation
                // bundle can explicitly list several dense operations.
                const auto owners = row.value("for_operation", json(legacy_operation));
                if (owners.is_array() ? std::find(owners.begin(), owners.end(), op.name) == owners.end()
                                      : owners != op.name) continue;
            }
            require(!quant_profile, "Ambiguous activation quantization profile");
            quantizer = &quant_factory(row);
            require(!op.format || &op.format->activation == &quantizer->layout,
                    "Dense and activation PTX formats differ");
            quant_profile = &row;
        }
    }

    const Variant* candidate(const json& file, ShapeDense s, int workers) const {
        for (const auto& v : variants)
            if (v.meta.at("file") == file && v.constraints.supports(s, workers)) return &v;
        return nullptr;
    }

    const Variant* default_variant(ShapeDense s) const {
        if (profile && profile->contains("default_files")) {
            for (const auto& item : profile->at("default_files")) {
                if (!in_range(item.at("m_range"), s.m)) continue;
                if (auto* v = candidate(item.at("file"), s, sms))
                    return v;
            }
        }
        return nullptr;
    }

    std::shared_ptr<DenseWarmup::Decision> shortlist(ShapeDense shape, ShapeDense key, tune::Mode mode) {
        std::vector<const Variant*> items;
        for (const auto& item : variants)
            if (item.constraints.supports(shape, sms)) items.push_back(&item);
        require(!items.empty(), "No compatible full tile in manifest");
        if (mode == tune::Mode::Fast) {
            auto end = std::stable_partition(items.begin(), items.end(),
                [&](const Variant* item) { return use_fast(item->meta, key.m); });
            if (end != items.begin()) items.erase(end, items.end());
        }
        // A default can warm up the timer but never bypass a measurement.
        auto pilot = std::find(items.begin(), items.end(), default_variant(key));
        if (pilot != items.end()) std::iter_swap(items.begin(), pilot);
        auto choice = std::make_shared<DenseWarmup::Decision>();
        if (items.size() == 1) {
            choice->winner = load_kernel(items.front(), shape);
        } else {
            for (auto* v : items) choice->kernels.push_back(load_kernel(v, shape, false, true));
        }
        return choice;
    }

    glptx_plan measured(ShapeDense s, ShapeDense key, tune::Mode mode, bool cached_only) {
        // Different legal candidate sets cannot share an index into a shortlist.
        if (!(key == s)) {
            for (const auto& v : variants) {
                if (v.constraints.supports(s, sms) != v.constraints.supports(key, sms)) {
                    key = s;
                    break;
                }
            }
        }
        auto best = full.find(key);
        if (mode == tune::Mode::Fast && best != full.end()) {
            std::lock_guard<std::mutex> guard(best->second->mutex);
            if (best->second->winner) return glptx_plan(best->second->winner, s, key.m);
        }
        auto& cache = mode == tune::Mode::Max ? full : fast;
        auto it = cache.find(key);
        if (it == cache.end()) {
            require(!cached_only, "Warm up this PTX GEMM before CUDA graph capture");
            it = cache.emplace(key, shortlist(s, key, mode)).first;
        }
        auto& choice = it->second;
        std::lock_guard<std::mutex> guard(choice->mutex);
        if (choice->winner) return glptx_plan(choice->winner, s, key.m);
        require(!cached_only, "Warm up this PTX GEMM before CUDA graph capture");
        auto warmup = std::make_shared<DenseWarmup>(*choice->kernels.front(), choice, tuner, mode);
        warmup->candidates.reserve(choice->kernels.size());
        size_t workspace = 0;
        for (const auto& kernel : choice->kernels) {
            warmup->candidates.emplace_back(kernel, s);
            workspace = std::max(workspace, warmup->candidates.back().scratch_bytes);
        }
        // An acquired plan can be released without ever being submitted.
        // Drop its weak reference before tracking another pending handle.
        auto& pending = choice->pending;
        pending.erase(std::remove_if(pending.begin(), pending.end(),
                      [](const auto& plan) { return plan.expired(); }), pending.end());
        pending.emplace_back(warmup);
        return glptx_plan(s, key.m, workspace, std::move(warmup));
    }

    // Called under mutex. Only the choice is shared across M. Tensor maps,
    // grid dimensions and reduction workspace always use the real shape.
    glptx_plan make_plan(ShapeDense s, tune::Mode mode, bool cached_only = false) {
        require(op.format, "Expected a dense PTX manifest");
        check_dimensions(*op.format, s.m, s.n, s.k);
        CUcontext current;
        check(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
        require(ctx == current, "PTX dispatch requires its original CUDA context");
        if (manifest.is_null()) return glptx_plan(load_kernel(nullptr, s, cached_only), s);
        if (!s.m) {
            for (const auto& v : variants)
                if (v.constraints.supports(s)) return glptx_plan(load_kernel(&v, s, cached_only), s);
            throw std::runtime_error("No compatible PTX weight layout for N and K");
        }
        if (auto it = exact.find(s); it != exact.end())
            return glptx_plan(load_kernel(it->second, s, cached_only), s);

        ShapeDense key{buckets(s.m), s.n, s.k};
        if (int64_t(key.m) * std::max(s.n, s.k) > INT32_MAX) key = s;
        if (key.m != s.m) {
            auto hit = exact.find(key);
            if (hit != exact.end()) {
                if (hit->second->constraints.supports(s, sms))
                    return glptx_plan(load_kernel(hit->second, s, cached_only), s, key.m);
                key = s;
            }
        }
        if (mode == tune::Mode::Disabled) {
            const auto* v = default_variant(s);
            require(v, "No compatible default PTX for this shape");
            return glptx_plan(load_kernel(v, s, cached_only), s);
        }
        return measured(s, key, mode, cached_only);
    }

    glptx_plan* acquire(ShapeDense s, bool cached_only = false) {
        std::lock_guard<std::mutex> guard(mutex);
        return new glptx_plan(make_plan(s, options->policy.load(), cached_only));
    }

    const glptx_plan* borrow(ShapeDense s) {
        std::lock_guard<std::mutex> guard(mutex);
        const auto mode = options->policy.load();
        if (auto* p = pinned.find(s, mode)) return p;
        borrowed.push_back(make_plan(s, mode, false));
        pinned.add(s, mode, &borrowed.back());
        return &borrowed.back();
    }
};
