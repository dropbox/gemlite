// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

struct QuantKernel {
    // Quantizer choices enter the index only after selection.
    const QuantKernel* resolved() const { return this; }
    CUmodule module = nullptr;
    CUcontext ctx;
    unsigned max_grid_y;
    QuantAdapter adapter;
    std::string file, checksum;
    fs::path path;
    std::once_flag once;
    std::atomic<bool> loaded{false};
    QuantKernel(const glptx_dispatch& d, const json& row, const json& variant)
        : ctx(d.ctx), max_grid_y(device_info(d.options->device).max_grid_y),
          adapter(d.quantizer->make(row,variant,device_info(d.options->device))), file(variant.at("file")) {
        fs::path filename = file;
        require(!file.empty() && file != "." && file != ".." && filename == filename.filename() && filename.extension() == ".ptx", "Invalid activation path");
        path = d.quant_dir / filename;
        checksum = variant.at("body_sha256").get<std::string>();
    }
    bool supports(const ActivationKey& key) const {
        return std::visit([&](const auto& f) {
            return f.supports(key) && f.supports_grid(key.m,key.k,max_grid_y);
        }, adapter);
    }

    void ensure(CUstream stream) {
        if (loaded.load(std::memory_order_acquire)) return;
        CUstreamCaptureStatus capture;
        check(cuStreamIsCapturing(stream, &capture), "quantizer capture");
        require(capture == CU_STREAM_CAPTURE_STATUS_NONE, "Warm up this activation PTX before CUDA capture");
        std::call_once(once, [&] {
            load_module();
            loaded.store(true, std::memory_order_release);
        });
    }
    void load_module() {
        auto text = read_file(path);
        require(sha256(text) == checksum, "Quantizer checksum mismatch");
        CUcontext current;
        check(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
        require(current == ctx, "Quantizer requires its dispatch context");
        std::string cubin;
        const void* image = text.c_str();
        if (auto ptxas = configured_ptxas(); !ptxas.empty()) {
            cubin = compile_with_ptxas(text, checksum, extract_ptx_target(text), ptxas);
            image = cubin.data();
        }
        check(cuModuleLoadData(&module, image), "load activation quantizer");
        try {
            auto load = [&](const std::string& name, size_t pointers, size_t dims,
                            unsigned threads = 0, unsigned shared = 0) {
                CUfunction f;
                check(cuModuleGetFunction(&f, module, name.c_str()), name.c_str());
                // NVFP4 derives a variable block size at launch.
                if (threads) configure_launch(f, threads, shared);
                size_t offset, size;
                for (size_t i = 0; i < pointers + dims; ++i) {
                    check(cuFuncGetParamInfo(f, i, &offset, &size), "quantization parameter");
                    require(size == (i < pointers ? 8U : 4U), "Bad quantization parameter");
                }
                require(cuFuncGetParamInfo(f, pointers+dims, &offset, &size) == CUDA_ERROR_INVALID_VALUE,
                        "Extra quantization parameter");
                return f;
            };
            std::visit([&](auto& f){ f.load_functions(load); }, adapter);
        } catch (...) {
            cuModuleUnload(module);
            module = nullptr;
            throw;
        }
    }
    ~QuantKernel() {
        if (module && cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
            cuModuleUnload(module);
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
    }
};

struct glptx_quant {
    std::vector<std::unique_ptr<QuantKernel>> kernels;
    QuantKernel* primary = nullptr;
    const ActivationLayout& format;
    bool single = false;
    mutable tune::Tuner tuner;
    tune::Buckets buckets;
    bool split_at_l2 = false;
    mutable Selections<ActivationKey, QuantKernel> selected;
    mutable std::mutex writer;

    glptx_quant(const glptx_dispatch& d, const json& row) : format(d.quantizer->layout), tuner(d.options) {
        const auto& doc = d.quant_manifest.is_null() ? d.manifest : d.quant_manifest;
        if (!d.quant_manifest.is_null() || doc.value("kernel_type", "") == "activation_quant") {
            if (!d.retune) buckets.load(doc);
            split_at_l2 = doc.value("split_at_l2", false);
        }
        std::set<std::string> unavailable;
        if (row.contains("file")) {
            kernels.emplace_back(std::make_unique<QuantKernel>(d,row,row));
            primary = kernels.front().get();
        } else {
            const auto& variants = doc.at("variants");
            require(variants.is_array() && !variants.empty(), "Missing activation variants");
            const auto& info = device_info(d.options->device);
            for (const auto& v : variants) {
                if (v.contains("operation") && v.at("operation") != row.at("operation")) continue;
                if (v.contains("target") && v.at("target") != d.target) continue;
                if ((!info.cluster_launch && v.value("ctas_per_row", 1u) > 1) ||
                    (v.contains("threads") && launch_size(v.at("threads")) > unsigned(info.max_threads)) ||
                    (v.contains("shared_bytes") && launch_size(v.at("shared_bytes")) > unsigned(info.max_shared))) {
                    unavailable.insert(v.at("file").get<std::string>());
                    continue;
                }
                for (const auto& k : kernels) require(k->file != v.at("file"), "Duplicate activation variant");
                kernels.emplace_back(std::make_unique<QuantKernel>(d,row,v));
                if (v.at("file") == row.at("default_file")) primary = kernels.back().get();
            }
            if (!primary && !kernels.empty() && unavailable.count(row.at("default_file").get<std::string>()))
                primary = kernels.front().get();
            require(primary, "No compatible activation default_file");
        }
        single = kernels.size() == 1;
        if (d.retune) return;
        for (const auto* group : tuned_groups(row, d.device_name)) {
            for (auto it=group->begin(); it!=group->end(); ++it) {
                // A saved cluster launch may be unavailable on a partitioned device.
                if (!unavailable.empty() && unavailable.count(it.value().get<std::string>())) continue;
                auto key = ActivationKey::parse(it.key());
                require(!selected.find(key, tune::Mode::Disabled), "Duplicate autotuned_shapes key: " + it.key());
                auto variant = std::find_if(kernels.begin(), kernels.end(),
                    [&](const auto& v){ return v->file == it.value(); });
                require(variant != kernels.end(), "Unknown activation autotuned_shapes target");
                require((*variant)->supports(key), "Invalid activation key");
                // A full result also satisfies fast mode.
                selected.add(key, tune::Mode::Disabled, variant->get());
                selected.add(key, tune::Mode::Max, variant->get());
            }
        }
    }

    template<class Launch>
    QuantKernel* resolve(const ActivationKey& key, CUstream stream, const QuantArgs& args, Launch launch) const {
        const auto mode = tuner.options->policy.load();
        // Preserve explicit entries even when they are inside an interval.
        if (auto* hit = selected.find(key, mode)) return hit;
        auto group = key;
        group.m = buckets(key.m);
        // Dynamic scaling rereads X after amax. A second static pack
        // also needs room for the packed output and scales.
        const size_t row = size_t(key.stride) * sizeof(uint16_t);
        const size_t input_row = args.residual ? 2 * row : row;
        const size_t output_row = std::visit([&](const auto& f){ return f.output_bytes(key.k); }, primary->adapter)
                                  + (args.updated ? row : 0);
        if (split_at_l2 && group.m != key.m) {
            const auto row_bytes = input_row + (key.dynamic ? 0 : output_row);
            const int last_fit = (tuner.options->l2_bytes - 1) / row_bytes;
            group.m = key.m <= last_fit ? std::min(group.m, last_fit) : std::max(group.m, last_fit + 1);
        }
        // The L2 split can move the representative across a variant boundary.
        if (group.m != key.m) {
            for (const auto& v : kernels)
                if (v->supports(group) != v->supports(key)) {
                    group.m = key.m;
                    break;
                }
        }
        // Cache the actual M as well as the measured bucket. A capture may
        // reuse a resident choice but must never trigger tuning or a load.
        std::lock_guard<std::mutex> guard(writer);
        if (auto* hit = selected.find(key, mode)) return hit;
        auto* hit = group.m == key.m ? nullptr : selected.find(group, mode);
        if (!hit && (mode == tune::Mode::Disabled || single)) {
            if (primary->supports(key)) hit = primary;
            else for (const auto& v : kernels) {
                if (v->supports(key)) { hit = v.get(); break; }
            }
            require(hit, "No activation kernel supports this input and grid");
        }
        CUstreamCaptureStatus capture;
        check(cuStreamIsCapturing(stream, &capture), "quantizer capture");
        if (hit) {
            if (capture == CU_STREAM_CAPTURE_STATUS_NONE) selected.add(key, mode, hit);
            return hit;
        }
        require(capture == CU_STREAM_CAPTURE_STATUS_NONE, "Warm up this activation PTX before CUDA capture");
        CUcontext current;
        check(cuCtxGetCurrent(&current), "quantizer context");
        require(current == primary->ctx, "Quantizer requires its original CUDA context");
        std::vector<std::string> files;
        size_t pilot = 0;
        std::vector<QuantKernel*> candidates;
        for (const auto& k : kernels) {
            if (!k->supports(key)) continue;
            if (k.get() == primary) pilot = files.size();
            k->ensure(stream);
            files.push_back(k->file);
            candidates.push_back(k.get());
        }
        require(!candidates.empty(), "No activation kernel supports this input and grid");
        auto remember = [&](QuantKernel* kernel) {
            selected.add(group, mode, kernel);
            if (group.m != key.m) selected.add(key, mode, kernel);
            return kernel;
        };
        if (candidates.size() == 1) return remember(candidates.front());

        // Keep most of the L2 buffer for eviction. Dynamic scaling can read
        // the input twice (amax and packing), so give copies half the budget.
        const size_t copy_budget = tuner.options->l2_bytes / (key.dynamic ? 8 : 4);
        tune::Inputs inputs{key.m*input_row, key.m*output_row, copy_budget};
        // Static packing may read a freshly written activation. Dynamic
        // scaling already measures the reuse between amax and packing.
        inputs.measure_reuse = !key.dynamic;
        // An in-place residual must be updated only once, after the winner
        // is selected. Never feed one timing sample's sum into the next.
        tune::Temporary trial_sum;
        if (args.residual && args.residual == args.updated)
            require(trial_sum.allocate(key.m * row, stream, *tuner.options),
                    "Insufficient memory for RMSNorm tuning");
        const size_t best = tuner.measure(group, key.m, files, mode, stream, inputs, pilot,
            [&](tune::Layer& layer) {
                auto data = args;
                if (trial_sum.ptr) data.updated = trial_sum.ptr;
                data.x = layer.buffer(args.x, key.m*row);
                if (args.residual) data.residual = layer.buffer(args.residual, key.m*row);
                if (layer.full) {
                    const size_t rows = format.scale_row_multiple;
                    const size_t padded = (key.m + rows - 1) / rows * rows;
                    data.out = layer.buffer(args.out, size_t(key.m)*key.k*format.activation_bits/8, false);
                    data.scales = layer.buffer(args.scales, padded*format.scale_bytes(key.k), false);
                    data.meta = layer.buffer(args.meta, sizeof(float), !key.dynamic);
                    data.scratch = layer.buffer(args.scratch, sizeof(float), false);
                    data.weight = layer.buffer(args.weight, sizeof(float));
                    if (data.updated) data.updated = layer.buffer(data.updated, key.m*row, false);
                }
                return data;
            },
            [&](size_t i, CUstream capture, const QuantArgs& data) {
                return launch(*candidates[i], capture, data);
            });
        return remember(candidates[best]);
    }
};
