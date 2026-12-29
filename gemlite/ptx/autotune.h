// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

#include "gemlite_ptx.h"
#include <atomic>
#include <memory>
#include "json.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <map>
#include <numeric>
#include <random>
#include <string_view>
#include <type_traits>
#include <utility>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// The operation adapter supplies compatible candidates, the shape key and
// an enqueue callback. Timing and recording never inspect an operation ABI.
namespace gemlite_ptx {
namespace tuning {
using json = gemlite_ptx::Json;
enum class Mode { Disabled, Fast, Max };

inline Mode mode(const char* name) {
    if (!name) name = std::getenv("GEMLITE_PTX_AUTOTUNE");
    if (!name || std::string_view(name) == "fast") return Mode::Fast;
    if (std::string_view(name) == "max") return Mode::Max;
    if (std::string_view(name) == "none" || std::string_view(name) == "None" ||
        std::string_view(name) == "off") return Mode::Disabled;
    throw std::invalid_argument("PTX autotune must be fast, max or none");
}

inline void check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char* reason = nullptr;
    cuGetErrorString(status, &reason);
    throw std::runtime_error(std::string("PTX autotune: ") + (reason ? reason : std::to_string(status)));
}

inline void require_uncaptured(CUstream stream) {
    CUstreamCaptureStatus status;
    check(cuStreamIsCapturing(stream, &status));
    if (status != CU_STREAM_CAPTURE_STATUS_NONE)
        throw std::runtime_error("Warm up this PTX shape before CUDA graph capture");
}

struct Stream {
    CUstream value = nullptr;
    Stream() { check(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING)); }
    Stream(const Stream&) = delete;
    ~Stream() { cuStreamDestroy(value); }
};

struct Event {
    CUevent value = nullptr;
    Event() { check(cuEventCreate(&value, CU_EVENT_DEFAULT)); }
    Event(const Event&) = delete;
    ~Event() { cuEventDestroy(value); }
};

struct Graph {
    CUgraphExec exec = nullptr;
    Graph() = default;
    Graph(const Graph&) = delete;
    ~Graph() { if (exec) cuGraphExecDestroy(exec); }

    template<class Enqueue>
    void record(CUstream stream, Enqueue enqueue) {
        CUgraph graph = nullptr;
        check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        try {
            enqueue();
        } catch (...) {
            cuStreamEndCapture(stream, &graph);
            if (graph) cuGraphDestroy(graph);
            throw;
        }
        check(cuStreamEndCapture(stream, &graph));
        const auto status = cuGraphInstantiate(&exec, graph, 0);
        cuGraphDestroy(graph);
        check(status);
    }
};

struct Options {
    mutable std::mutex allocator_mutex;
    std::atomic<Mode> policy;
    glptx_alloc_fn alloc = nullptr;
    glptx_free_fn release = nullptr;
    CUdevice device{};
    int l2_bytes = 0;

    explicit Options(Mode mode) : policy(mode) {}
};

// All candidate graphs share the same temporary storage. Only allocation
// failure can shrink a max batch. Propagate other driver errors.
struct Temporary {
    CUdeviceptr ptr = 0;
    CUstream stream = nullptr;
    glptx_free_fn release = nullptr;
    Temporary() = default;
    Temporary(const Temporary&) = delete;

    bool allocate(size_t bytes, CUstream st, const Options& opts) {
        stream = st;
        glptx_alloc_fn alloc;
        {
            std::lock_guard<std::mutex> guard(opts.allocator_mutex);
            alloc = opts.alloc;
            release = opts.release;
        }
        if (alloc) {
            ptr = alloc(bytes, st, opts.device);
        } else {
            const auto rc = cuMemAllocAsync(&ptr, bytes, st);
            if (rc == CUDA_ERROR_OUT_OF_MEMORY) return false;
            check(rc);
        }
        if (ptr & 15) throw std::runtime_error("Unaligned PTX tuning allocation");
        return ptr != 0;
    }
    ~Temporary() {
        if (!ptr) return;
        if (release) {
            // The normal path already completed its last timing round.
            // An external allocator may immediately recycle the address,
            // including on the default (null) stream.
            if (std::uncaught_exceptions()) cuStreamSynchronize(stream);
            release(ptr);
        } else {
            cuMemFreeAsync(ptr, stream);
        }
    }
};

// The operation declares its buffers once. Without a base address this
// computes the allocation size and returns the original layer. Subsequent
// layers preserve alignment, including views into unaligned inputs.
struct Layer {
    bool full;
    CUstream stream;
    CUdeviceptr base = 0;
    size_t bytes = 0;

    CUdeviceptr buffer(CUdeviceptr src, size_t length, bool read = true) {
        if (!src) return 0;
        const size_t offset = bytes + (src & 15);
        bytes = (offset + length + 15) & ~size_t(15);
        if (!base) return src;
        if (read) check(cuMemcpyDtoDAsync(base + offset, src, length, stream));
        return base + offset;
    }
};

// A cache-sized memset leaves dirty lines that can be written back during
// the next sample. Read the scratch without modifying it.
// Derived from GemLite's vectorized load_ptr (two 16-byte loads per lane).
// Reduce the reads to a guarded checksum per thread. The module's sink is private
// to tuning and never aliases a caller buffer or the eviction allocation.
struct CacheReader {
    CUcontext ctx{};
    CUmodule module{};
    CUfunction function{};

    unsigned blocks;
    CacheReader() {
        CUdevice device;
        int sms;
        check(cuCtxGetDevice(&device));
        check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
        blocks = 4u * sms;
        static constexpr char source[] = R"ptx(
.version 7.0
.target sm_75
.address_size 64
.global .align 4 .b32 sink;
.visible .entry touch(.param .u64 data, .param .u32 bytes)
.reqntid 128
{
    .reg .pred %done, %second, %keep;
    .reg .b32 %index, %step, %bytes, %thread, %next, %sum, %v<4>;
    .reg .b64 %base, %addr;
    ld.param.u64 %base, [data];
    ld.param.u32 %bytes, [bytes];
    mov.u32 %thread, %tid.x;
    mov.u32 %index, %ctaid.x;
    mov.u32 %step, %nctaid.x;
    shl.b32 %step, %step, 12;
    shl.b32 %index, %index, 12;
    mad.lo.u32 %index, %thread, 16, %index;
    mov.b32 %sum, 0;
loop:
    setp.ge.u32 %done, %index, %bytes;
    @%done bra finish;
    cvt.u64.u32 %addr, %index;
    add.u64 %addr, %base, %addr;
    ld.global.cg.v4.b32 {%v0,%v1,%v2,%v3}, [%addr];
    xor.b32 %v0, %v0, %v1;
    xor.b32 %v2, %v2, %v3;
    xor.b32 %sum, %sum, %v0;
    xor.b32 %sum, %sum, %v2;
    add.u32 %next, %index, 2048;
    setp.lt.u32 %second, %next, %bytes;
    @%second ld.global.cg.v4.b32 {%v0,%v1,%v2,%v3}, [%addr+2048];
    @%second xor.b32 %v0, %v0, %v1;
    @%second xor.b32 %v2, %v2, %v3;
    @%second xor.b32 %sum, %sum, %v0;
    @%second xor.b32 %sum, %sum, %v2;
    add.u32 %index, %index, %step;
    bra loop;
finish:
    // Make every load observable while avoiding sink traffic for zero-filled scratch.
    setp.eq.u32 %keep, %sum, 0xffffffff;
    @%keep red.global.xor.b32 [sink], %sum;
    ret;
}
)ptx";
        check(cuCtxGetCurrent(&ctx));
        check(cuModuleLoadData(&module, source));
        const auto rc = cuModuleGetFunction(&function, module, "touch");
        if (rc != CUDA_SUCCESS) {
            cuModuleUnload(module);
            check(rc);
        }
    }
    CacheReader(const CacheReader&) = delete;
    ~CacheReader() {
        if (cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
            cuModuleUnload(module);
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
    }

    void read(CUdeviceptr ptr, unsigned bytes, CUstream stream) const {
        bytes &= ~15u;
        if (!bytes) return;
        void* args[] = {&ptr, &bytes};
        check(cuLaunchKernel(function, std::min(blocks, 1 + (bytes - 1) / 4096), 1, 1, 128, 1, 1, 0, stream, args, nullptr));
    }
};

// Serialize timing and clock warmup per device. CUDA modules belong to
// contexts, so share the reader only across tuners in the same context.
struct DeviceTiming {
    using Clock = std::chrono::steady_clock;
    std::mutex mutex;
    Clock::time_point last_measure{};
    std::map<unsigned long long, std::weak_ptr<CacheReader>> readers;
    static DeviceTiming& get(CUdevice device) {
        static std::mutex lock;
        static std::map<CUdevice, DeviceTiming> devices;
        std::lock_guard<std::mutex> guard(lock);
        return devices[device];
    }
    std::shared_ptr<CacheReader> reader() {
        CUcontext ctx;
        unsigned long long id;
        check(cuCtxGetCurrent(&ctx));
        check(cuCtxGetId(ctx, &id));
        for (auto it = readers.begin(); it != readers.end(); ) {
            if (it->second.expired()) it = readers.erase(it);
            else ++it;
        }
        auto& slot = readers[id];
        if (auto shared = slot.lock()) return shared;
        auto shared = std::make_shared<CacheReader>();
        slot = shared;
        return shared;
    }
};
// Fast mode uses a cache budget for input rotation and read-only eviction.
struct Inputs {
    size_t input_bytes, other_bytes;
    size_t max_copy_bytes = SIZE_MAX;
    bool measure_reuse = false;
    bool streaming(size_t cache) const { return input_bytes + other_bytes >= 2*cache; }
};

inline float elapsed(const Event& start, const Event& stop) {
    float ms;
    check(cuEventElapsedTime(&ms, start.value, stop.value));
    return ms * 1000.f;
}

inline float median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return (values[(values.size()-1)/2] + values[values.size()/2]) * 0.5f;
}
// Only dispatch keys are rounded. A missing or empty list keeps exact M.
struct Buckets {
    std::vector<int> bounds;

    void load(const json& doc) {
        if (!doc.contains("buckets")) return;
        const auto& items = doc.at("buckets");
        if (!items.is_array()) throw std::invalid_argument("Expected buckets array");
        for (const auto& item : items) {
            if (!item.is_number_integer() || item <= 0 || item > INT32_MAX ||
                    (!bounds.empty() && item <= bounds.back()))
                throw std::invalid_argument("Expected strictly increasing positive int32 buckets");
            bounds.push_back(item.get<int>());
        }
    }

    int operator()(int m) const {
        if (!m || bounds.empty()) return m;
        const auto it = std::lower_bound(bounds.begin(), bounds.end(), m);
        return it == bounds.end() ? bounds.back() : *it;
    }
};

struct Tuner {
    std::shared_ptr<CacheReader> reader;  // Lazy, accessed under the device timing lock.
    const std::shared_ptr<Options> options;
    mutable std::mutex mutex;
    json records = json::object();
    explicit Tuner(std::shared_ptr<Options> options) : options(std::move(options)) {}

    json results() const {
        std::lock_guard<std::mutex> lock(mutex);
        return records;
    }

    // Dispatch owns the typed lookup cache. JSON is only a measurement report.
    // Each layer captures one complete operation including scratch initialization.
    template<class Key, class MakeLayer, class Enqueue, class Prepare = std::nullptr_t>
    size_t measure(const Key& key, int measured_m, const std::vector<std::string>& names,
                   Mode policy, CUstream stream, const Inputs& in, size_t pilot_index,
                   MakeLayer make_layer, Enqueue enqueue, Prepare prepare = nullptr) {
        const size_t count = names.size();
        if (pilot_index >= count || policy == Mode::Disabled)
            throw std::logic_error("No compatible candidates for PTX autotuning");
        require_uncaptured(stream);
        auto& device = DeviceTiming::get(options->device);
        std::lock_guard<std::mutex> device_lock(device.mutex);
        const bool max_mode = policy == Mode::Max;
        Layer layout{max_mode, stream};
        auto first = make_layer(layout);
        std::vector<decltype(first)> inputs{first};
        constexpr size_t max_layers = 16;
        std::vector<Temporary> storage(max_mode ? max_layers - 1 : 1);
        const size_t cache_bytes = max_mode || in.streaming(options->l2_bytes) ? 0 : options->l2_bytes;
        size_t used = 0;
        if (max_mode && layout.bytes > 0) {
            // The caller owns layer zero. Grow one layer at a time until
            // the allocator runs out of room, with no L2 allocation or flush.
            for (auto& block : storage) {
                if (!block.allocate(layout.bytes, stream, *options)) break;
                Layer next{true, stream, block.ptr};
                inputs.push_back(make_layer(next));
            }
        } else if (cache_bytes) {
            if (!reader) reader = device.reader();
            if (!storage[0].allocate(cache_bytes, stream, *options))
                throw std::runtime_error("Insufficient memory for PTX L2 eviction. "
                                         "Use set_autotune(None) or precompute the shape.");
            check(cuMemsetD8Async(storage[0].ptr, 0, cache_bytes, stream));
        }

        Stream recorder;
        Graph pilot;
        pilot.record(recorder.value, [&] { check(enqueue(pilot_index, recorder.value, first)); });
        auto time_once = [&](const Graph& g) {
            Event begin, end;
            check(cuEventRecord(begin.value, stream));
            check(cuGraphLaunch(g.exec, stream));
            check(cuEventRecord(end.value, stream));
            check(cuEventSynchronize(end.value));
            return elapsed(begin, end);
        };
        check(cuGraphUpload(pilot.exec, stream));
        using Clock = DeviceTiming::Clock;
        unsigned warmup = 1;
        if (device.last_measure == Clock::time_point{} ||
                Clock::now() - device.last_measure >= std::chrono::seconds(2)) {
            // Prime the GPU on a representative kernel after a gap in timing.
            const float us = std::max(1.f, time_once(pilot));
            warmup = std::clamp(unsigned(std::ceil(5000.f/us)), 1u, 1024u);
            for (unsigned r = 1; r < warmup; ++r) check(cuGraphLaunch(pilot.exec, stream));
        }
        const float estimate = time_once(pilot);
        const size_t capacity = layout.bytes ? (1 + std::min(cache_bytes, in.max_copy_bytes) / layout.bytes) : 1;
        auto extend = [&](size_t target) {
            while (inputs.size() < std::min(target, capacity)) {
                Layer next{false, stream, storage[0].ptr + used};
                inputs.push_back(make_layer(next));
                used += layout.bytes;
            }
        };
        auto clear = [&] {
            if (!cache_bytes) return;
            if (used < cache_bytes) {
                for (int pass = 0; pass < 2; ++pass)
                    reader->read(storage[0].ptr + used, cache_bytes - used, stream);
            }
            if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) prepare(*reader, stream);
        };
        auto capture = [&](Graph& graph, size_t i) {
            graph.record(recorder.value, [&] {
                for (const auto& layer : inputs) check(enqueue(i, recorder.value, layer));
            });
            check(cuGraphUpload(graph.exec, stream));
        };
        if (!max_mode && capacity >= 2) {
            // A short batch amortizes the event/launch floor on tiny kernels.
            constexpr float window_us = 128.f;
            extend(estimate < 50.f ? 64 : 4);
            if (estimate < 50.f && inputs.size() < capacity) {
                Graph batch;
                capture(batch, pilot_index);
                clear();
                const float us = std::max(1.f, time_once(batch));
                extend(size_t(std::ceil(window_us * inputs.size() / us)));
            }
        }
        const size_t layers = inputs.size();
        // For recently produced activations time a cold pass and two warm
        // passes together. Never replay a short set of dense weights hot.
        const size_t footprint = used + layout.bytes + in.other_bytes;
        const unsigned replays = in.measure_reuse && footprint < cache_bytes ? 3 : 1;
        std::vector<Graph> graphs(count);
        for (size_t i = 0; i < count; ++i) capture(graphs[i], i);
        std::vector<size_t> order(count);
        std::iota(order.begin(), order.end(), 0);
        std::vector<float> medians(count);
        std::vector<unsigned> counts(count);
        std::minstd_rand random;
        auto run = [&](unsigned rounds) {
            const size_t n = order.size();
            struct Sample { Event start, stop; size_t index; };
            std::vector<Sample> batch(n * rounds);
            for (unsigned r = 0; r < rounds; ++r) {
                if (r % 2 == 0) std::shuffle(order.begin(), order.end(), random);
                else std::reverse(order.begin(), order.end());
                for (size_t j = 0; j < n; ++j) {
                    auto& sample = batch[r*n+j];
                    sample.index = order[j];
                    clear();
                    check(cuEventRecord(sample.start.value, stream));
                    for (unsigned pass = 0; pass < replays; ++pass)
                        check(cuGraphLaunch(graphs[sample.index].exec, stream));
                    check(cuEventRecord(sample.stop.value, stream));
                }
            }
            check(cuStreamSynchronize(stream));
            // A single score per candidate, computed only from this stage.
            std::vector<std::vector<float>> samples(count);
            for (const auto& sample : batch)
                samples[sample.index].push_back(elapsed(sample.start, sample.stop)/(layers * replays));
            for (size_t i : order) {
                medians[i] = median(std::move(samples[i]));
                counts[i] += rounds;
            }
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return medians[a] == medians[b] ? a < b : medians[a] < medians[b];
            });
        };

        run(2);
        json warmup_us = json::object();
        if (max_mode) {
            // Rank the two warmup replays. Only fresh finalist samples
            // contribute to the selected kernel and its reported median.
            constexpr size_t max_finalists = 10;
            for (size_t i = 0; i < count; ++i) warmup_us[names[i]] = medians[i];
            order.resize(std::min(count, max_finalists));
            std::fill(counts.begin(), counts.end(), 0);
            run(16);
        } else {
            const float fastest = medians[order.front()];
            const float cutoff = fastest * (in.measure_reuse ? 1.10f : 1.08f);
            while (order.size() > 1 && medians[order.back()] > cutoff)
                order.pop_back();
            if (order.size() > 1) run(8);
        }
        device.last_measure = Clock::now();
        const size_t best = order.front();
        json times = json::object(), samples_per_file = json::object();
        for (size_t i = 0; i < count; ++i) {
            if (!counts[i]) continue;
            times[names[i]] = medians[i];
            samples_per_file[names[i]] = counts[i];
        }
        std::lock_guard<std::mutex> lock(mutex);
        auto& record = records[key.str()];
        record = {
            {"bucket_m", key.m}, {"measured_m", measured_m},
            {"file", names[best]}, {"median_us", times}, {"trials", counts[best]},
            {"mode", max_mode ? "max" : "fast"}, {"samples", samples_per_file},
            {"pilot", names[pilot_index]}, {"warmup", warmup},
            {"layers", layers}, {"replays", replays},
            {"l2_bytes", options->l2_bytes}, {"eviction_bytes", cache_bytes-used}
        };
        if (max_mode) record["warmup_us"] = std::move(warmup_us);
        return best;
    }
};
} // namespace tuning
} // namespace gemlite_ptx
