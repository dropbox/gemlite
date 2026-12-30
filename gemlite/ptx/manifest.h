// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

struct Operation {
    std::string name;
    const Format* format = nullptr;

    std::string layout_name(const json& doc, const std::string& target) const {
        if (doc.contains("weight_layout")) return doc.at("weight_layout").get<std::string>();
        // Early schema-1 exports declared the layout only on the variants.
        for (const auto& v : doc.at("variants"))
            if (v.at("operation") == name && v.at("target") == target)
                return v.at("layout").get<std::string>();
        throw std::runtime_error("Missing PTX weight layout for " + name + " on " + target);
    }

    void select(json& doc, const char* requested, const std::string& target) {
        name = requested ? std::string(requested) : doc.value("default_operation", legacy_operation);
        if (doc.contains("operations")) {
            const auto& ops = doc.at("operations");
            require(ops.is_object() && ops.contains(name), "Unknown PTX operation: " + name);
            const auto& op = ops.at(name);
            if (op.contains("weight_layout")) doc["weight_layout"] = op.at("weight_layout");
            const auto& f = dense_layout(op.at("abi").get_ref<const std::string&>(), layout_name(doc, target));
            require(op.at("kernel_type") == "dense" &&
                    op.at("activation_bits") == f.activation_bits && op.at("weight_bits") == f.weight_bits &&
                    op.at("group_size") == f.group_size && op.at("has_alpha") == bool(f.has_alpha) &&
                    op.at("scale_dtype") == f.scale_dtype && op.at("output_dtype") == f.output_dtype &&
                    op.at("acc_dtype") == f.acc_dtype && op.at("k_alignment") == f.k_alignment &&
                    (!op.contains("n_alignment") || op.at("n_alignment") == f.panel_n) &&
                    op.at("scale_row_multiple") == f.scale_row_multiple,
                    "Incompatible dense operation descriptor: " + name);
            format = &f;
        } else {
            require(name == legacy_operation, "Missing operation descriptor: " + name);
            format = &dense_layout(nv::linear.abi, layout_name(doc, target));
        }
    }
};

// Parse once. Even an unseen M should only do integer checks in the router.
struct Constraints {
    std::array<int, 3> tile;
    int n_alignment, fixed_m, min_k, splits, min_workers, stream_step;
    bool m_tail, n_tail;

    Constraints(const json& v, const Format& f) {
        const auto& c = v.at("constraints");
        tile = c.at("mnk_multiple").get<std::array<int,3>>();
        n_alignment = f.panel_n;
        fixed_m = c.value("fixed_m", 0);
        min_k = c.value("min_k", 1);
        splits = c.value("k_splits", 1);
        min_workers = c.value("min_workers_per_tile", 0);
        stream_step = v.value("scheduler", "") == "stream_k" ? f.panel_k : 0;
        m_tail = c.value("m_tail", false);
        n_tail = c.value("n_tail", false);
        require(tile[0] > 0 && tile[1] > 0 && tile[2] > 0 && c.at("fixed_nk").is_null() &&
                (!c.contains("fixed_m") || fixed_m > 0) && min_k > 0 && splits > 0 && min_workers >= 0 &&
                (!n_tail || f.supports_n_tail) && c.at("index_bits") == 32 && c.at("pointer_alignment") == 16,
                "Invalid dense PTX constraints");
    }

    bool supports(ShapeDense s, int sms = 0) const {
        auto [m,n,k] = s;
        auto [bm,bn,bk] = tile;
        if (n % n_alignment || (!n_tail && n % bn) || k % bk || k < min_k || k / bk < splits)
            return false;
        if (!m) return true;  // Weight packing
        if ((fixed_m && m != fixed_m) || (!m_tail && m % bm)) return false;
        if (!sms || (!min_workers && !stream_step)) return true;
        const int64_t tiles = int64_t(1+(m-1)/bm) * (1+(n-1)/bn);
        if (min_workers && tiles > sms/min_workers) return false;
        return !stream_step || tiles * (1+(k-1)/stream_step) * sms <= UINT32_MAX;
    }
};

struct Variant {
    const json& meta;
    Constraints constraints;
    explicit Variant(const json& v, const Format& f) : meta(v), constraints(v, f) {}
};

struct Artifact {
    json header;
    std::string source;
    size_t offset;
    const char* body() const { return source.c_str() + offset; }
};

const json* dispatch_profile(const json& manifest, const Operation& op, const std::string& device,
                             const std::string& target) {
    if (!manifest.contains("dispatch_profiles"))
        return nullptr;
    const auto& profiles = manifest.at("dispatch_profiles");
    require(profiles.is_array(), "Invalid dispatch_profiles");
    const json* match = nullptr;
    for (const auto& p : profiles) {
        // Schema 1 originally had only dense profiles. Filter by type before
        // reading any operation-specific fields or parsing shape keys.
        if (p.contains("kernel_type") && p.at("kernel_type") != "dense")
            continue;
        if (p.at("operation") != op.name || p.at("target") != target ||
            !profile_matches(p, device) ||
            p.at("layout") != manifest.at("weight_layout"))
            continue;
        require(!match, "Ambiguous PTX dispatch profile");
        match = &p;
    }
    return match;
}

bool in_range(const json& range, int dim) {
    require(range.is_array() && range.size() == 2 &&
                range[0].is_number_integer() && range[1].is_number_integer() &&
                range[0] > 0 && range[0] <= range[1] && range[1] <= INT32_MAX,
            "Invalid PTX dispatch interval");
    return range[0] <= dim && dim <= range[1];
}

void check_dimensions(const glptx_format& f, int m, int n, int k) {
    require(m >= 0 && n > 0 && k > 0 && k % f.k_alignment == 0 && int64_t(m) * k < (1LL << 31) &&
                int64_t(n) * k < (1LL << 31) && int64_t(m) * n < (1LL << 31),
            "Unsupported PTX dimensions or scale alignment");
}

ShapeDense parse_dense_shape(const glptx_format& format, const std::string& key) {
    const char* cur = key.data();
    const char* end = cur + key.size();
    auto dim = [&](bool last) {
        int value;
        auto result = std::from_chars(cur, end, value);
        if (result.ec != std::errc{} || *cur == '0' || value <= 0 ||
            (last ? result.ptr != end : result.ptr == end || *result.ptr != 'x'))
            throw std::runtime_error("Invalid autotuned_shapes key (expected MxKxN): " + key);
        cur = last ? result.ptr : result.ptr + 1;
        return value;
    };
    // ShapeDense and the native API use M,N,K. Manifest keys are in M,K,N order.
    const int m = dim(false), k = dim(false), n = dim(true);
    check_dimensions(format, m, n, k);
    return {m, n, k};
}
