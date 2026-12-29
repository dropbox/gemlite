// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#include "gemlite_ptx.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <cstdio>
#include "json.h"
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

struct ShapeDense {
    int m, n, k;
};

void check(CUresult status) {
    if (status != CUDA_SUCCESS)
        throw std::runtime_error("CUDA setup failed: " + std::to_string(status));
}

// Include the external C ABI call, reading each query, and consuming the result.
// All queries are prepared and shuffled before timing. No kernel launches.
void time_lookups(glptx_dispatch* dispatch, const std::vector<ShapeDense>& queries) {
    std::vector<double> ns;
    const size_t rounds = (1000000 + queries.size() - 1) / queries.size();
    uintptr_t sum = 0;
    for (int trial = 0; trial < 21; ++trial) {
        const auto begin = Clock::now();
        for (size_t i = 0; i < rounds; ++i)
            for (const auto& s : queries)
                sum += reinterpret_cast<uintptr_t>(glptx_resolve(dispatch, s.m, s.n, s.k));
        const auto end = Clock::now();
        ns.push_back(std::chrono::duration<double, std::nano>(end - begin).count() /
                     (rounds * queries.size()));
    }
    std::sort(ns.begin(), ns.end());
    std::cout << "median_ns=" << ns[10] << " p10_ns=" << ns[2] << " p90_ns=" << ns[18]
              << " checksum=" << sum << '\n';
}

int main(int argc, char** argv) try {
    if (argc != 2 && !(argc == 3 && std::string(argv[2]) == "--bundled"))
        throw std::runtime_error("usage: bench_lookup manifest.json [--bundled] or supply M K N file rows on stdin");
    check(cuInit(0));
    CUdevice device;
    CUcontext ctx;
    check(cuDeviceGet(&device, 0));
    check(cuDevicePrimaryCtxRetain(&ctx, device));
    check(cuCtxSetCurrent(ctx));

    glptx_dispatch* dispatch = nullptr;
    auto start = Clock::now();
    if (glptx_open_tuned(argv[1], nullptr, "none", &dispatch))
        throw std::runtime_error(glptx_error());
    const auto open = std::chrono::duration<double, std::micro>(Clock::now() - start);
    std::cout << "open_us=" << open.count() << '\n';

    std::vector<ShapeDense> exact, other;
    auto add = [&](auto& shapes, ShapeDense s, const std::string& file) {
        const auto* p = glptx_resolve(dispatch, s.m, s.n, s.k);
        if (!p) throw std::runtime_error(glptx_error());
        if (!*glptx_id(p) || (!file.empty() && file != std::string(glptx_id(p)) + ".ptx") ||
            p != glptx_resolve(dispatch, s.m, s.n, s.k))
            throw std::runtime_error("Wrong or unstable plan for " + file);
        shapes.push_back(s);
    };
    if (argc == 3) {
        gemlite_ptx::Json doc;
        std::ifstream(argv[1]) >> doc;
        char name[256]{};
        check(cuDeviceGetName(name, sizeof(name), device));
        const auto& groups = doc.at("dispatch_profiles").at(0).at("autotuned_shapes");
        auto winners = groups.is_object() ? groups : gemlite_ptx::Json::object();
        if (groups.is_array()) {
            for (const auto& group : groups) {
                const auto& devices = group.at("device");
                if (std::find(devices.begin(), devices.end(), name) != devices.end())
                    winners.update(group.at("shapes"));
            }
        }
        for (auto it = winners.begin(); it != winners.end(); ++it) {
            ShapeDense s{};
            if (std::sscanf(it.key().c_str(), "%dx%dx%d", &s.m, &s.k, &s.n) != 3)
                throw std::runtime_error("Invalid bundled shape key");
            add(exact, s, it.value());
        }
        // Audit entries say which shapes ran correctly, not which kernel won.
        std::unordered_set<std::string> seen;
        for (const auto& v : doc.at("variants")) {
            for (const auto& r : v.at("validated_shapes")) {
                auto key = r[0].dump() + "x" + r[1].dump() + "x" + r[2].dump();
                if (!winners.contains(key) && seen.insert(key).second)
                    add(other, {r[0],r[2],r[1]}, "");
            }
        }
    } else {
        ShapeDense s;
        std::string file;
        while (std::cin >> s.m) {
            if (!(std::cin >> s.k >> s.n >> file))
                throw std::runtime_error("Expected M K N file rows");
            add(exact, s, file);
        }
        if (!std::cin.eof()) throw std::runtime_error("Invalid query");
    }
    if (exact.empty() && other.empty()) throw std::runtime_error("Empty query set");
    auto measure = [&](const auto& shapes) {
        std::vector<ShapeDense> queries;
        while (queries.size() < 8192)
            queries.insert(queries.end(), shapes.begin(), shapes.end());
        std::mt19937 rng(42);
        std::shuffle(queries.begin(), queries.end(), rng);
        std::cout << "shapes=" << shapes.size() << " shuffled ";
        time_lookups(dispatch, queries);
        std::fill(queries.begin(), queries.end(), shapes.front());
        std::cout << "repeat ";
        time_lookups(dispatch, queries);
    };
    if (!exact.empty()) {
        std::cout << (argc == 3 ? "exact " : "input ");
        measure(exact);
    }
    if (!other.empty()) {
        std::cout << "non-exact ";
        measure(other);
    }
    glptx_close(dispatch);
    check(cuDevicePrimaryCtxRelease(device));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}