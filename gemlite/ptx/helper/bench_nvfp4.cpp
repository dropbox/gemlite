// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
// Native throughput and host submission timings for prepacked NVFP4 GEMM.
#include "gemlite_ptx.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int layers = 16;
constexpr int rounds = 24;

void cuda(CUresult status) {
    if (status == CUDA_SUCCESS)
        return;
    const char* msg = nullptr;
    cuGetErrorString(status, &msg);
    throw std::runtime_error(msg ? msg : "CUDA driver error");
}

struct Allocation {
    CUdeviceptr ptr = 0;
    explicit Allocation(size_t bytes) { if (bytes) cuda(cuMemAlloc(&ptr, bytes)); }
    ~Allocation() { if (ptr) cuMemFree(ptr); }
    Allocation(const Allocation&) = delete;
};

template <size_t N> double median(std::array<double, N> a) {
    std::sort(a.begin(), a.end());
    return (a[(N - 1) / 2] + a[N / 2]) / 2;
}

// For each projection check a full-K output element, using values from the
// original host buffers. Scales are E4M3 values with upper nibble 3.
float decode(unsigned byte, int j, unsigned scale) {
    constexpr float lut[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    unsigned x = (byte >> (4 * (j % 2))) & 15;
    float s = (1.f + (scale & 7) / 8.f) * ((scale & 8) ? 1.f : .5f);
    return ((x & 8) ? -1 : 1) * lut[x & 7] * s;
}

void run(const char* path, int m, int n, int k) {
    glptx_plan* plan = nullptr;
    if (glptx_load(path, m, n, k, &plan))
        throw std::runtime_error(glptx_error());
    CUstream stream;
    cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    const size_t a_bytes = size_t(m) * k / 2, b_bytes = size_t(n) * k / 2;
    const size_t sx_bytes = a_bytes / 8, sw_bytes = b_bytes / 8, c_bytes = size_t(m) * n * 2;
    const size_t bytes = a_bytes + b_bytes + sx_bytes + sw_bytes;
    Allocation arena(layers * (bytes + c_bytes));
    const bool pack = glptx_requires_pack(plan);
    Allocation staging(pack ? b_bytes + sw_bytes : 16);
    Allocation alphas(layers * 256);
    // All layers share one stream, so partials are dead before the next GEMM.
    const size_t capacity = glptx_workspace_bytes(plan);
    Allocation scratch(capacity);
    std::vector<uint64_t> data(bytes / 8);
    auto* raw = reinterpret_cast<unsigned char*>(data.data());
    std::mt19937_64 rng(1);
    std::array<glptx_call*, layers> calls{};
    std::array<glptx_weights*, layers> weights{};
    std::array<glptx_buffers, layers> buffers{};
    std::array<CUdeviceptr, layers> sample{};
    std::array<float, layers> reference{};
    for (int i = 0; i < layers; ++i) {
        CUdeviceptr base = arena.ptr + i * (bytes + c_bytes);
        glptx_buffers bufs{base,
                           base + a_bytes,
                           base + a_bytes + b_bytes,
                           base + a_bytes + b_bytes + sx_bytes,
                           alphas.ptr + i * 256,
                           base + bytes};
        float alpha = 1.f / (1 << (8 + i % 3));
        for (size_t j = 0; j < data.size(); ++j) {
            uint64_t bits = rng();
            data[j] = j < (a_bytes + b_bytes) / 8
                          ? bits
                          : (bits & 0x0f0f0f0f0f0f0f0fULL) | 0x3030303030303030ULL;
        }
        const int row = (i * m / layers + 11 * i + 3) % m, col = (i * n / layers + 17 * i + 5) % n;
        float acc = 0;
        for (int j = 0; j < k; ++j) {
            const auto* sa = raw + a_bytes + b_bytes;
            const auto* sb = sa + sx_bytes;
            acc += decode(raw[row * (k / 2) + j / 2], j, sa[row * (k / 16) + j / 16]) *
                   decode(raw[a_bytes + col * (k / 2) + j / 2], j, sb[(j / 16) * n + col]);
        }
        reference[i] = acc * alpha;
        sample[i] = bufs.c + 2 * (size_t(row) * n + col);
        cuda(cuMemcpyHtoD(base, raw, bytes));
        cuda(cuMemcpyHtoD(bufs.alpha, &alpha, sizeof(alpha)));
        if (pack) {
            cuda(cuMemcpyDtoDAsync(staging.ptr, bufs.b, b_bytes, stream));
            cuda(cuMemcpyDtoDAsync(staging.ptr + b_bytes, bufs.b_scales, sw_bytes, stream));
            cuda(glptx_pack_weights(plan, staging.ptr, staging.ptr + b_bytes, bufs.b, bufs.b_scales,
                                    stream));
        }
        buffers[i] = bufs;
        if (i == 0 && !*glptx_id(plan))
            cuda(glptx_gemm_workspace(plan, &bufs, scratch.ptr, capacity, stream));
        if (glptx_bind_weights(plan, bufs.b, bufs.b_scales, &weights[i]) ||
            glptx_bind_workspace(plan, &bufs, scratch.ptr, capacity, &calls[i]))
            throw std::runtime_error(glptx_error());
    }
    cuda(cuCtxSynchronize());
    auto submit = [&] {
        for (auto* call : calls)
            cuda(glptx_launch(call, stream));
    };
    auto verify = [&] {
        cuda(cuStreamSynchronize(stream));
        for (int i = 0; i < layers; ++i) {
            uint16_t word;
            cuda(cuMemcpyDtoH(&word, sample[i], sizeof(word)));
            uint32_t bits = uint32_t(word) << 16;
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            if (!std::isfinite(value) ||
                std::abs(value - reference[i]) > 0.004f * std::abs(reference[i]) + 1e-5f)
                throw std::runtime_error("FP32 sample mismatch on layer " + std::to_string(i));
        }
    };
    submit();
    verify();

    CUgraph graph;
    CUgraphExec exec;
    cuda(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    submit();
    cuda(cuStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    cuda(cuGraphGetNodes(graph, nullptr, &nodes));
    if (nodes != layers * (glptx_workspace_bytes(plan) ? 2u : 1u))
        throw std::runtime_error("Unexpected CUDA graph size");
    std::vector<CUgraphNode> captured(nodes);
    cuda(cuGraphGetNodes(graph, captured.data(), &nodes));
    size_t kernel_nodes = 0;
    for (auto node : captured) {
        CUgraphNodeType type;
        cuda(cuGraphNodeGetType(node, &type));
        if (type == CU_GRAPH_NODE_TYPE_KERNEL)
            ++kernel_nodes;
        else if (type != CU_GRAPH_NODE_TYPE_MEMSET)
            throw std::runtime_error("Unexpected CUDA graph node type");
    }
    if (kernel_nodes < layers)
        throw std::runtime_error("Expected at least one kernel node per layer");
    cuda(cuGraphInstantiate(&exec, graph, 0));
    // Time the actual workload, excluding graph upload and lazy initialization.
    std::array<CUevent, rounds + 1> events;
    for (auto& event : events)
        cuda(cuEventCreate(&event, 0));
    auto replay = [&](int count) {
        for (int i = 0; i < count; ++i)
            cuda(cuGraphLaunch(exec, stream));
    };
    auto elapsed_ms = [&](int i) {
        float ms;
        cuda(cuEventElapsedTime(&ms, events[i], events[i + 1]));
        if (!std::isfinite(ms) || ms <= 0)
            throw std::runtime_error("Invalid CUDA event duration");
        return double(ms);
    };
    auto warm = [&](int count) {
        cuda(cuEventRecord(events[0], stream));
        replay(count);
        cuda(cuEventRecord(events[1], stream));
        cuda(cuEventSynchronize(events[1]));
        return elapsed_ms(0);
    };
    replay(2);
    const double graph_ms = warm(2) / 2;
    const int window_replays = std::max(1, int(std::ceil(100.0 / graph_ms)));
    std::array<double, 4> recent{};
    double warmup_ms = 0;
    int windows = 0;
    // Compare four consecutive windows. A short fixed replay count can
    // finish before clocks stabilize, even with already-compiled kernels.
    for (;;) {
        double ms = warm(window_replays);
        warmup_ms += ms;
        recent[windows++ % recent.size()] = ms;
        auto [lo, hi] = std::minmax_element(recent.begin(), recent.end());
        if (warmup_ms >= 2000 && *hi <= 1.01 * *lo)
            break;
        if (warmup_ms >= 6000)
            throw std::runtime_error("Unstable warmup: four windows did not settle within 1%");
    }

    const int repeats = std::max(1, int(std::ceil(30.0 * window_replays / median(recent))));
    // Queue ahead, so CPU scheduling and per-sample synchronizations do
    // not introduce idle intervals. Use the same stream for every event.
    replay(1);
    for (int i = 0; i < rounds; ++i) {
        cuda(cuEventRecord(events[i], stream));
        replay(repeats);
    }
    cuda(cuEventRecord(events.back(), stream));
    cuda(cuEventSynchronize(events.back()));
    std::array<double, rounds> ms{}, host_us{};
    for (int i = 0; i < rounds; ++i)
        ms[i] = elapsed_ms(i) / (layers * repeats);
    verify();
    // Rotate the three API paths to balance ordering effects. Synchronization
    // and output checks are outside all host timing windows.
    std::array<double, rounds> prepared_us{}, weights_us{};
    for (int trial = -3; trial < rounds; ++trial) {
        for (int step = 0; step < 3; ++step) {
            int path = (trial + 3 + step) % 3;
            if (trial < 0) {
                for (auto ptr : sample) cuda(cuMemsetD16Async(ptr, 0x7fc0, 1, stream));
                cuda(cuStreamSynchronize(stream));
            }
            auto t = std::chrono::steady_clock::now();
            if (path == 0) {
                submit();
            } else if (path == 1) {
                for (auto& b : buffers)
                    cuda(glptx_gemm_workspace(plan, &b, scratch.ptr, capacity, stream));
            } else {
                for (int i = 0; i < layers; ++i) {
                    auto& b = buffers[i];
                    cuda(glptx_launch_weights_workspace(weights[i], b.a, b.a_scales, b.alpha, b.c,
                                                        scratch.ptr, capacity, stream));
                }
            }
            auto elapsed = std::chrono::steady_clock::now() - t;
            cuda(cuStreamSynchronize(stream));
            if (trial < 0) {
                verify();
            } else {
                auto& timings = path == 0 ? host_us : path == 1 ? prepared_us : weights_us;
                timings[trial] = std::chrono::duration<double, std::micro>(elapsed).count() / layers;
            }
        }
    }
    verify();
    std::array<double, rounds / 2> first, last;
    std::copy_n(ms.begin(), first.size(), first.begin());
    std::copy_n(ms.begin() + first.size(), last.size(), last.begin());
    const double drift = 100.0 * (median(last) / median(first) - 1.0);
    const double latency = median(ms);
    std::sort(ms.begin(), ms.end());
    const double p10 = ms[rounds / 10], p90 = ms[rounds - 1 - rounds / 10];
    const bool stable = std::abs(drift) <= 1.0 && p90 <= 1.01 * p10;
    std::printf(
        "kernel=%s M=%d N=%d K=%d nodes=%zu gpu_ms=%.6f TFLOPs=%.3f host_submit_us=%.4f "
        "prepared_us=%.4f weights_us=%.4f checks=pass warmup_ms=%.1f replays=%d samples=%d min_ms=%.6f p10_ms=%.6f "
        "p90_ms=%.6f drift_pct=%.3f timing=%s\n",
        glptx_id(plan), m, n, k, nodes, latency, 2. * m * n * k / latency / 1e9, median(host_us),
        median(prepared_us), median(weights_us), warmup_ms, repeats, rounds, ms.front(), p10, p90, drift, stable ? "stable" : "unstable");
    for (auto event : events)
        cuda(cuEventDestroy(event));
    cuda(cuGraphExecDestroy(exec));
    cuda(cuGraphDestroy(graph));
    for (auto* call : calls)
        glptx_unbind(call);
    for (auto* w : weights) glptx_unbind_weights(w);
    glptx_release(plan);
    cuda(cuStreamDestroy(stream));
    if (!stable)
        throw std::runtime_error("Unstable timing: over 1% drift or p90/p10 spread");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 5)
        throw std::invalid_argument("usage: bench_nvfp4 MANIFEST_OR_PTX M N K");
    cuda(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    cuda(cuDeviceGet(&dev, 0));
    cuda(cuDevicePrimaryCtxRetain(&ctx, dev));
    cuda(cuCtxSetCurrent(ctx));
    run(argv[1], std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
    cuda(cuDevicePrimaryCtxRelease(dev));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
