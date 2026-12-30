// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#include "gemlite_ptx.h"
#include "autotune.h"
#include "json.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <atomic>
#include <deque>
#include <vector>
#include <string_view>
#include <charconv>
#include <cstring>
#include <variant>
#include <utility>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <map>
#include <set>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "sha256.h"
#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

using json = gemlite_ptx::Json;
namespace fs = std::filesystem;
namespace tune = gemlite_ptx::tuning;


namespace glptx_detail {
thread_local std::string error;

void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void check(CUresult status, const char* where) {
    if (status == CUDA_SUCCESS)
        return;
    const char* detail = nullptr;
    cuGetErrorString(status, &detail);
    throw std::runtime_error(std::string(where) + ": " + (detail ? detail : std::to_string(status)));
}

static constexpr uintmax_t kMaxArtifactBytes = 2u << 20;    // 2 MiB for PTX/cubin files
static constexpr uintmax_t kMaxJsonBytes = 4u << 20;        // 4 MiB for JSON manifests
static constexpr int kMaxJsonDepth = 64;                    // Max JSON nesting depth
static constexpr size_t kMaxPtxasOutputBytes = 64u << 10;   // 64 KiB cap on ptxas stderr/stdout

std::string read_file(const fs::path& path, uintmax_t max_bytes = kMaxArtifactBytes) {
    std::error_code ec;
    require(fs::is_regular_file(path, ec) && !ec, "Expected a regular file: " + path.string());
    const uintmax_t sz = fs::file_size(path, ec);
    require(!ec && sz <= max_bytes, "File exceeds maximum supported size: " + path.string());
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot open " + path.string());
    std::string bytes(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !f.read(bytes.data(), static_cast<std::streamsize>(sz)))
        throw std::runtime_error("Cannot read " + path.string());
    return bytes;
}

json parse_json(std::string_view text) {
    return json::parse(text, static_cast<size_t>(kMaxJsonBytes), kMaxJsonDepth);
}

json read_json_file(const fs::path& path) {
    return parse_json(read_file(path, kMaxJsonBytes));
}

#include "ptxas.h"
#include "device.h"

#include "formats.h"
#include "manifest.h"

Artifact read_artifact(fs::path path, const json* variant, const std::string& target,
                       const Operation& op, int m, int n, int k) {
    if (variant) {
        const std::string fname_str = variant->at("file").get<std::string>();
        fs::path filename = fname_str;
        require(!fname_str.empty() && fname_str != "." && fname_str != ".." &&
                filename == filename.filename() && filename.extension() == ".ptx",
                "Expected a local PTX filename");
        path = path.parent_path() / filename;
    }
    require(path.extension() == ".ptx", "Expected manifest JSON or PTX");
    auto src = read_file(path);
    const std::string prefix = "// gemlite_ptx ";
    auto newline = src.find('\n');
    require(src.compare(0, prefix.size(), prefix) == 0 && newline != std::string::npos,
            "Missing GemLite PTX header");
    auto h = parse_json(src.substr(prefix.size(), newline - prefix.size()));
    auto body = std::string_view(src).substr(newline + 1);
    const auto& entry = h.at("entry").get_ref<const std::string&>();
    require(!entry.empty() && entry.find('\0') == std::string::npos, "Invalid PTX entry symbol");
    require(h.at("schema") == 1 &&
                h.at("id") == path.stem().string() && Constraints(h, *op.format).supports({m,n,k}) &&
                h.at("operation") == op.name && h.at("accumulation") == op.format->acc_dtype && h.at("target") == target &&
                body.find(".target " + target) != std::string_view::npos,
            "Incompatible PTX launch contract");
    require(h.at("body_sha256") == sha256(body), "PTX body checksum mismatch");
    if (variant) {
        const auto& launch = h.at("launch");
        const auto shared = std::max(launch_size(launch.at("shared_bytes")),
                                     launch_size(launch.value("reduce_shared_bytes", json(0u))));
        require((!variant->contains("shared_bytes") || launch_size(variant->at("shared_bytes")) == shared) &&
                    h.at("layout") == variant->at("layout") &&
                    h.at("constraints") == variant->at("constraints") &&
                    h.at("body_sha256") == variant->at("body_sha256") &&
                    (launch.value("scheduler", "") == variant->value("scheduler", "") ||
                     (!variant->contains("scheduler") && launch.value("scheduler", "") == "grid_stride")),
                "Stale PTX manifest");
    }
    return {std::move(h), std::move(src), newline + 1};
}

struct Module;
struct ModuleSlot {
    std::mutex mutex;
    std::weak_ptr<Module> value;
};
struct Module {
    std::shared_ptr<ModuleSlot> slot;
    CUmodule module = nullptr;
    CUfunction fn = nullptr, pack = nullptr, reduce = nullptr;
    CUcontext ctx = nullptr;

    Module(const Artifact& a, CUcontext context, const Contract& contract, const Format& fmt) : ctx(context) {
        char log[4096]{};
        CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* values[] = {log, reinterpret_cast<void*>(sizeof(log))};
        std::string cubin;
        const void* image = a.body();
        if (auto ptxas = configured_ptxas(); !ptxas.empty()) {
            cubin = compile_with_ptxas(
                std::string_view(a.body(), a.source.size() - a.offset),
                a.header.at("body_sha256").get<std::string>(),
                a.header.at("target").get<std::string>(),
                ptxas);
            image = cubin.data();
        }
        CUresult status = cuModuleLoadDataEx(&module, image, 2, options, values);
        if (status != CUDA_SUCCESS)
            check(status, (std::string("cuModuleLoadDataEx ") + log).c_str());
        try {
            const auto& entry = a.header.at("entry").get_ref<const std::string&>();
            check(cuModuleGetFunction(&fn, module, entry.c_str()), "cuModuleGetFunction");
            const auto& launch = a.header.at("launch");
            configure_launch(fn, launch.at("threads"), launch.at("shared_bytes"));
            auto validate_args = [&](CUfunction function) {
                size_t offset, size, index = 0;
                auto param = [&](size_t expected, size_t bytes) {
                    check(cuFuncGetParamInfo(function, index++, &offset, &size), "cuFuncGetParamInfo");
                    require(size == bytes && offset == expected, "PTX parameter ABI mismatch");
                };
                if (contract.abi == Abi::Legacy || contract.abi == Abi::LegacyW64) {
                    for (size_t i = 0; i < 6; ++i) param(i*8, 8);
                    for (size_t i = 0; i < 9; ++i) param(48+i*4, 4);
                    param(84, 1);
                    for (size_t i = 0; i < 3; ++i) param(88+i*8, 8);
                    if (contract.abi == Abi::LegacyW64) param(128, 640);
                } else {
                    // validate() checked the order and types against the ABI.
                    size_t pos = 0;
                    for (const auto& arg : launch.at("params")) {
                        if (arg.at(0) == "maps") break;
                        const auto& type = arg.at(1);
                        const size_t bytes = type == "ptr" || type == "u64" ? 8 : 4;
                        param(pos, bytes);
                        pos += bytes;
                    }
                    if (contract.maps) param(128, contract.maps * sizeof(CUtensorMap));
                }
                require(cuFuncGetParamInfo(function, index, &offset, &size) == CUDA_ERROR_INVALID_VALUE,
                        "Extra PTX parameters");
            };
            validate_args(fn);
            if (contract.reduction != Reduction::None) {
                check(cuModuleGetFunction(&reduce, module, fmt.reduce), "Missing PTX reduction");
                configure_launch(reduce, contract.reduce_threads, contract.reduce_shared);
                validate_args(reduce);
            }
            if (fmt.pack && a.header.at("layout") == fmt.layout)
                check(cuModuleGetFunction(&pack, module, fmt.pack), "Missing PTX weight packer");
        } catch (...) {
            cuModuleUnload(module);
            throw;
        }
    }
    Module(const Module&) = delete;
    ~Module() {
        if (cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
            cuModuleUnload(module);
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
    }
};

std::shared_ptr<Module> cached(const Artifact& a, CUcontext ctx, const Contract& contract, const Format& fmt) {
    unsigned long long id;
    check(cuCtxGetId(ctx, &id), "cuCtxGetId");
    auto key = std::to_string(id) + ":" + a.header.at("body_sha256").get<std::string>() + ":" +
               a.header.at("entry").dump() + ":" + a.header.at("launch").dump() + ":" + a.header.at("layout").dump();
    if (auto ptxas = configured_ptxas(); !ptxas.empty()) key += ":" + ptxas;
    // Only one compilation per live module. Other contexts can JIT independently.
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<ModuleSlot>> cache;
    std::shared_ptr<ModuleSlot> slot;
    {
        std::lock_guard<std::mutex> guard(mutex);
        auto& entry = cache[key];
        slot = entry.lock();
        if (!slot) {
            slot = std::make_shared<ModuleSlot>();
            entry = slot;
            if (cache.size() > 64) {
                for (auto i = cache.begin(); i != cache.end();) {
                    if (i->second.expired()) i = cache.erase(i);
                    else ++i;
                }
            }
        }
    }
    std::lock_guard<std::mutex> guard(slot->mutex);
    if (auto old = slot->value.lock()) return old;
    auto result = std::make_shared<Module>(a, ctx, contract, fmt);
    result->slot = slot;
    slot->value = result;
    return result;
}

bool aligned(const glptx_buffers& b, bool alpha) {
    return (bool(b.a) & bool(b.b) & bool(b.a_scales) & bool(b.b_scales) & bool(b.c) & (bool(b.alpha) == alpha)) &&
           ((b.a | b.b | b.a_scales | b.b_scales | b.c | b.alpha) & 15) == 0;
}

template <class F> int setup(F fn) {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}
} // namespace glptx_detail

using namespace glptx_detail;

// Immutable properties needed before and after a bucket is tuned.
struct KernelInfo {
    const Format& format;
    CUcontext ctx;
    std::string layout, operation;
};

struct Kernel : KernelInfo {
    Constraints constraints;
    Contract contract;
    std::shared_ptr<Module> module;
    std::string name;
    unsigned threads, shared;
    int bm, bn, bucket;
    // Persistent PTX advances its logical tile by %nctaid.x.
    unsigned max_ctas = UINT32_MAX;

    Kernel(const Artifact& a, CUcontext ctx, const Operation& op, int sms)
        : KernelInfo{*op.format, ctx, a.header.at("layout").get<std::string>(), op.name},
          constraints(a.header, format), contract(format.validate(a.header, format)) {
        const auto& h = a.header;
        require(layout == format.layout, "PTX layout disagrees with operation");
        name = h.at("id").get<std::string>();
        if (h.at("launch").value("persistent", false) || contract.reduction != Reduction::None)
            max_ctas = sms;
        const auto& launch = h.at("launch");
        threads = launch_size(launch.at("threads"));
        shared = launch_size(launch.at("shared_bytes"));
        if (contract.reduction != Reduction::None) {
            require(launch.at("reduction") == format.reduce && contract.max_splits >= 2,
                    "Invalid PTX reduction");
            if (contract.reduction == Reduction::Split) {
                // A split is encoded as a shift. At least two workers must fit.
                const int count = constraints.min_workers;
                require(count >= 2 && !(count & (count-1)) && unsigned(count) <= contract.max_splits &&
                        uint64_t(count) * contract.panel_k <= unsigned(constraints.min_k),
                        "Invalid split-K worker range");
            }
        }
        bucket = h.at("launch").contains("abi") ? 0 : h.at("autotune").at("key").at("M_CLOSEST").get<int>();
        const auto& tile = h.at("constraints").at("mnk_multiple");
        bm = tile.at(0);
        bn = tile.at(1);
        module = cached(a, ctx, contract, format);
    }
};

namespace glptx_detail {
struct Launch {
    CUfunction fn;
    unsigned grid, threads, shared;
    CUfunction reduce = nullptr;
    unsigned reducers = 0, reduce_threads = 0, reduce_shared = 0;
    unsigned counters = 0;

    CUresult submit(void** extra, CUstream stream, CUdeviceptr scratch) const {
        if (counters) {
            auto rc = cuMemsetD32Async(scratch, 0, counters, stream);
            if (rc != CUDA_SUCCESS) return rc;
        }
        auto rc = cuLaunchKernel(fn, grid, 1, 1, threads, 1, 1, shared, stream, nullptr, extra);
        if (rc != CUDA_SUCCESS || !reducers) return rc;
        return cuLaunchKernel(reduce, reducers, 1, 1, reduce_threads, 1, 1, reduce_shared, stream, nullptr, extra);
    }
    CUresult submit(void* data, size_t bytes, CUstream stream, CUdeviceptr scratch = 0) const {
        void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, data, CU_LAUNCH_PARAM_BUFFER_SIZE,
                         &bytes, CU_LAUNCH_PARAM_END};
        return submit(extra, stream, scratch);
    }
};

struct Scalars {
    CUdeviceptr a, b, c, sa, sb, alpha;
    int m, n, k;
};
static_assert(offsetof(Scalars, k) == 56 && sizeof(CUtensorMap) == 128);
struct UnscaledScalars {
    CUdeviceptr a, b, c, sa, sb;
    int m, n, k;
};
static_assert(offsetof(UnscaledScalars, k) == 48);

struct Templates {
    Packet initial{};
    Templates(const Contract& cfg, const Format& f, int m, int n, int k) {
        f.encode(initial, cfg, f, {m,n,k});
    }
};

size_t packet_size(const Contract& cfg, const Format& f) {
    if (cfg.abi == Abi::Scalar)
        return (f.has_alpha ? offsetof(Scalars, k) : offsetof(UnscaledScalars, k)) + sizeof(int);
    if (cfg.scalar_bytes && !cfg.maps) return cfg.scalar_bytes;
    return offsetof(Packet, maps) + sizeof(CUtensorMap) * (cfg.abi == Abi::LegacyW64 ? 5 : cfg.maps);
}
} // namespace glptx_detail

struct DenseWarmup;

struct glptx_plan {
    Launch launch;
    ShapeDense shape;
    int bucket_m;
    Contract contract;
    size_t bytes, scratch_bytes = 0;
    unsigned split_shift = 0;
    std::shared_ptr<const Kernel> kernel;
    std::shared_ptr<const Templates> maps;
    std::shared_ptr<DenseWarmup> warmup;
    const glptx_plan* resolved() const;
    const KernelInfo& info() const;
    std::shared_ptr<const Kernel> packer() const;

    // A pending handle only needs the common metadata and worst-case
    // workspace. It must not pin a provisional kernel or its tensor maps.
    glptx_plan(ShapeDense s, int bucket, size_t workspace, std::shared_ptr<DenseWarmup> pending)
        : launch{}, shape(s), bucket_m(bucket), contract{}, bytes(0), scratch_bytes(workspace),
          warmup(std::move(pending)) {}

    glptx_plan(std::shared_ptr<const Kernel> kernel, ShapeDense s, int bucket = 0)
        : launch{kernel->module->fn, s.m == 0 ? 0u : unsigned((1+(s.m-1)/kernel->bm)*(1+(s.n-1)/kernel->bn)),
                 kernel->threads, kernel->shared}, shape(s), bucket_m(bucket ? bucket : s.m), contract(kernel->contract),
          bytes(packet_size(contract, kernel->format)), kernel(std::move(kernel)) {
        if (s.m && contract.reduction != Reduction::None) {
            const auto sched = schedule(contract, launch.grid, this->kernel->max_ctas, s.k, this->kernel->bn);
            launch.grid = sched.workers;
            launch.reducers = sched.reducers;
            launch.counters = sched.counters;
            launch.reduce_threads = contract.reduce_threads;
            launch.reduce_shared = contract.reduce_shared;
            launch.reduce = this->kernel->module->reduce;
            split_shift = sched.shift;
            scratch_bytes = sched.bytes;
        } else {
            launch.grid = std::min(launch.grid, this->kernel->max_ctas);
        }
        if (s.m && contract.maps)
            maps = std::make_shared<Templates>(contract, this->kernel->format, s.m, s.n, s.k);
    }
};

namespace glptx_detail {
#include "cache.h"

} // namespace glptx_detail

#include "dispatch.h"

namespace glptx_detail {
Scalars scalars(const glptx_plan& p, const glptx_buffers& b) {
    auto s = p.shape;
    return {b.a, b.b, b.c, b.a_scales, b.b_scales, b.alpha, s.m, s.n, s.k};
}

UnscaledScalars unscaled(const glptx_plan& p, const glptx_buffers& b) {
    auto s = p.shape;
    return {b.a, b.b, b.c, b.a_scales, b.b_scales, s.m, s.n, s.k};
}

// Keep the aligned stack frame entirely out of the scalar path.
[[gnu::noinline]] CUresult submit_maps(const glptx_plan& p, const glptx_buffers& b,
                                       CUstream stream, bool fixed_weights, CUdeviceptr scratch) {
    Packet buf;
    auto status = p.kernel->format.fill(p, b, scratch, buf, fixed_weights);
    if (status != CUDA_SUCCESS) return status;
    return p.launch.submit(&buf, p.bytes, stream, scratch);
}

CUresult submit(const glptx_plan& p, const glptx_buffers& b, CUstream stream, bool fixed_weights, CUdeviceptr scratch) {
    if (p.contract.abi != Abi::Scalar)
        return submit_maps(p, b, stream, fixed_weights, scratch);
    if (!p.kernel->format.has_alpha) {
        auto data = unscaled(p, b);
        return p.launch.submit(&data, p.bytes, stream);
    }
    auto data = scalars(p, b);
    return p.launch.submit(&data, p.bytes, stream);
}
} // namespace glptx_detail

const glptx_plan* DenseWarmup::measure(int bucket_m, const glptx_buffers& b, CUstream stream, CUdeviceptr scratch) {
    std::lock_guard<std::mutex> guard(decision->mutex);
    if (decision->winner) return &*selected;
    tune::require_uncaptured(stream);
    CUcontext ctx;
    check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
    const auto& first = candidates.front();
    require(ctx == first.kernel->module->ctx, "PTX tuning requires the plan's CUDA context");
    std::vector<std::string> files;
    for (const auto& plan : candidates) files.push_back(plan.kernel->name + ".ptx");
    const auto shape = first.shape;
    const auto& fmt = first.kernel->format;
    const size_t mk = size_t(shape.m)*shape.k, nk = size_t(shape.n)*shape.k;
    // Scale storage depends on the layout. Fast rotates B and its
    // scales. Max also gives each layer its own activations, output and alpha.
    const size_t a_bytes = mk * fmt.activation_bits / 8;
    // Respect the minimum scale storage guaranteed by this ABI.
    const size_t scale_rows = fmt.padded_scales ?
        (shape.m + fmt.scale_row_multiple-1) / fmt.scale_row_multiple * fmt.scale_row_multiple : shape.m;
    const size_t sa_bytes = scale_rows * fmt.activation.scale_bytes(shape.k);
    const size_t c_bytes = size_t(shape.m) * shape.n * sizeof(uint16_t);
    const size_t b_bytes = nk * fmt.weight_bits / 8;
    const size_t weight_rows = 1 + (shape.n - 1) / fmt.weight_rows_per_scale;
    const size_t sb_bytes = weight_rows * fmt.activation.scale_bytes(shape.k);
    tune::Inputs inputs{b_bytes + sb_bytes, a_bytes + sa_bytes + c_bytes};
    const ShapeDense key{bucket_m, shape.n, shape.k};
    const auto best = tuner->measure(key, shape.m, files, mode, stream, inputs, 0,
        [&](tune::Layer& layer) {
            auto args = b;
            args.b = layer.buffer(b.b, b_bytes);
            args.b_scales = layer.buffer(b.b_scales, sb_bytes);
            if (layer.full) {
                args.a = layer.buffer(b.a, a_bytes);
                args.a_scales = layer.buffer(b.a_scales, sa_bytes);
                args.alpha = layer.buffer(b.alpha, sizeof(float));
                args.c = layer.buffer(b.c, c_bytes, false);
            }
            return args;
        },
        [&](size_t i, CUstream capture, const glptx_buffers& args) {
            return submit(candidates[i], args, capture, false, scratch);
        },
        [&](const tune::CacheReader& reader, CUstream st) {
            // Model freshly quantized activations without timing quantization.
            reader.read(b.a, a_bytes, st);
            reader.read(b.a_scales, sa_bytes, st);
        });
    decision->winner = decision->kernels[best];
    for (const auto& pending : decision->pending)
        if (auto plan = pending.lock()) plan->select(best);
    decision->pending.clear();
    decision->kernels.clear();
    return &*selected;
}

namespace glptx_detail {
template<class F> CUresult launch_checked(F fn) {
    try {
        return fn();
    } catch (const std::exception& ex) {
        error = ex.what();
        return CUDA_ERROR_UNKNOWN;
    }
}

const glptx_plan& require_ready(const glptx_plan& plan) {
    auto* ready = plan.resolved();
    require(ready, "Warm up this shape with glptx_gemm_prepared or plan(...) before binding");
    return *ready;
}
} // namespace glptx_detail

struct glptx_call {
    Launch launch;
    CUdeviceptr workspace;
    size_t bytes;
    // The driver expects mutable pointers into this immovable launch packet.
    mutable void* extra[5];
    union { Scalars small; UnscaledScalars plain; };
    std::unique_ptr<Packet> packet;
    std::shared_ptr<Module> lifetime;

    glptx_call(const glptx_plan& p, const glptx_buffers& b, CUdeviceptr scratch)
        : launch(p.launch), workspace(scratch), bytes(p.bytes),
          extra{CU_LAUNCH_PARAM_BUFFER_POINTER, &small, CU_LAUNCH_PARAM_BUFFER_SIZE,
                &bytes, CU_LAUNCH_PARAM_END}, lifetime(p.kernel->module) {
        if (p.contract.abi == Abi::Scalar) {
            if (p.kernel->format.has_alpha) {
                small = scalars(p, b);
            } else {
                plain = unscaled(p, b);
                extra[1] = &plain;
            }
        } else {
            packet = std::make_unique<Packet>();
            check(p.kernel->format.fill(p, b, scratch, *packet, false), "binding tensor maps");
            extra[1] = packet.get();
        }
    }
    glptx_call(const glptx_call&) = delete;
    CUresult submit(CUstream stream) const {
        return launch.submit(extra, stream, workspace);
    }
};

struct glptx_weights {
    glptx_plan plan;
    CUdeviceptr b, sb;
    glptx_weights(const glptx_plan& p, CUdeviceptr data, CUdeviceptr scales)
        : plan(p), b(data), sb(scales) {
        const auto& cfg = p.contract;
        if (cfg.maps && cfg.sb_rows) {
            auto maps = std::make_shared<Templates>(*p.maps);
            check(p.kernel->format.bind(maps->initial, cfg, p.shape.k, b, sb), "binding weight maps");
            plan.maps = std::move(maps);
        }
    }
};

int glptx_bind_weights(const glptx_plan* p, CUdeviceptr b, CUdeviceptr sb, glptx_weights** out) {
    return setup([&] {
        require(p && p->shape.m && out && b && sb && ((b | sb) & 15) == 0,
                "Expected prepared aligned weights");
        *out = new glptx_weights(require_ready(*p), b, sb);
    });
}
void glptx_unbind_weights(glptx_weights* w) { delete w; }

CUresult glptx_launch_weights(const glptx_weights* w, CUdeviceptr a, CUdeviceptr sa,
                               CUdeviceptr alpha, CUdeviceptr c, CUstream stream) {
    return glptx_launch_weights_workspace(w, a, sa, alpha, c, 0, 0, stream);
}

CUresult glptx_launch_weights_workspace(const glptx_weights* w, CUdeviceptr a, CUdeviceptr sa,
        CUdeviceptr alpha, CUdeviceptr c, CUdeviceptr scratch, size_t bytes, CUstream stream) {
    if (!w || !a || !sa || !c || bool(alpha) != bool(w->plan.kernel->format.has_alpha) ||
        ((a | sa | alpha | c | scratch) & 15) ||
        (w->plan.scratch_bytes && (!scratch || bytes < w->plan.scratch_bytes)))
        return CUDA_ERROR_INVALID_VALUE;
    glptx_buffers buffers{a,w->b,sa,w->sb,alpha,c};
    return submit(w->plan, buffers, stream, true, scratch);
}

const char* glptx_error() { return error.c_str(); }
const char* glptx_id(const glptx_plan* plan) {
    if (!plan) return nullptr;
    plan = plan->resolved();
    return plan ? plan->kernel->name.c_str() : "";
}

int glptx_bucket_m(const glptx_plan* plan) { return plan ? plan->bucket_m : 0; }
const glptx_format* glptx_plan_format(const glptx_plan* plan) { return plan ? &plan->info().format : nullptr; }
const char* glptx_plan_operation(const glptx_plan* plan) { return plan ? plan->info().operation.c_str() : nullptr; }

const char* glptx_architecture(const char* kernels, int ordinal) {
    const char* target = nullptr;
    setup([&] {
        require(kernels && *kernels, "Missing PTX kernels directory");
        CUdevice device;
        check(cuDeviceGet(&device, ordinal), "cuDeviceGet");
        const auto& info = device_info(device);
        check_architecture(fs::absolute(kernels) / info.target, info);
        target = info.target.c_str();
    });
    return target;
}

int glptx_open(const char* path, glptx_dispatch** dispatch) {
    return glptx_open_tuned(path, nullptr, nullptr, dispatch);
}
int glptx_open_operation(const char* path, const char* operation, glptx_dispatch** dispatch) {
    return glptx_open_tuned(path, operation, nullptr, dispatch);
}
int glptx_open_tuned(const char* path, const char* operation, const char* mode, glptx_dispatch** dispatch) {
    return setup([&] {
        require(path && dispatch, "Missing path or dispatch");
        *dispatch = new glptx_dispatch(path, operation, mode);
    });
}

int glptx_open_ordered(const char* path, const char* operation, const char* mode, int retune,
                       glptx_dispatch** dispatch) {
    return setup([&] {
        require(path && dispatch && fs::path(path).extension() == ".json", "Ordered GEMM requires a manifest");
        require(!retune || tune::mode(mode) != tune::Mode::Disabled, "Enable fast or max for retuning");
        *dispatch = new glptx_dispatch(path, operation, mode, retune, true);
    });
}

int glptx_open_for_tuning(const char* path, const char* operation, const char* mode, glptx_dispatch** dispatch) {
    return setup([&] {
        require(path && dispatch && fs::path(path).extension() == ".json", "Retuning requires a PTX manifest");
        require(tune::mode(mode) != tune::Mode::Disabled, "Enable fast or max for retuning");
        *dispatch = new glptx_dispatch(path, operation, mode, true);
    });
}

int glptx_set_autotune(glptx_dispatch* d, const char* mode) {
    return setup([&] {
        require(d, "Missing PTX dispatch");
        d->options->policy.store(tune::mode(mode));
    });
}
int glptx_set_allocator(glptx_dispatch* d, glptx_alloc_fn alloc, glptx_free_fn release) {
    return setup([&] {
        require(d && alloc && release, "Missing PTX allocator callbacks");
        std::scoped_lock guard(d->mutex, d->options->allocator_mutex);
        d->options->alloc = alloc;
        d->options->release = release;
    });
}

[[gnu::cold, gnu::noinline]] static const glptx_plan* resolve_cold(
        glptx_dispatch* dispatch, int m, int n, int k) {
    const glptx_plan* result = nullptr;
    setup([&] {
        require(dispatch != nullptr, "Missing PTX dispatch");
        result = dispatch->borrow({m,n,k});
    });
    return result;
}

const glptx_plan* glptx_resolve(glptx_dispatch* dispatch, int m, int n, int k) {
    if (dispatch) {
        if (auto* p = dispatch->pinned.find({m,n,k}, dispatch->options->policy.load())) return p;
    }
    return resolve_cold(dispatch, m, n, k);
}

static glptx_plan* acquire(glptx_dispatch* dispatch, ShapeDense s, bool cached_only) {
    glptx_plan* plan = nullptr;
    setup([&] {
        require(dispatch, "Missing PTX dispatch");
        plan = dispatch->acquire(s, cached_only);
    });
    return plan;
}

glptx_plan* glptx_acquire(glptx_dispatch* dispatch, int m, int n, int k) {
    return acquire(dispatch, {m,n,k}, false);
}

glptx_plan* glptx_acquire_cached(glptx_dispatch* dispatch, int m, int n, int k) {
    return acquire(dispatch, {m,n,k}, true);
}

const char* glptx_dispatch_layout(const glptx_dispatch* dispatch) {
    return dispatch ? dispatch->weight_layout.c_str() : nullptr;
}

void glptx_close(glptx_dispatch* dispatch) { delete dispatch; }

int glptx_load(const char* path, int m, int n, int k, glptx_plan** plan) {
    return setup([&] {
        require(path && plan && m > 0, "Expected a path, plan and positive M");
        *plan = glptx_dispatch(path).acquire({m, n, k});
    });
}
int glptx_load_packer(const char* path, int n, int k, glptx_plan** plan) {
    return setup([&] {
        require(path && plan, "Missing path or plan");
        *plan = glptx_dispatch(path).acquire({0, n, k});
    });
}
const char* glptx_layout(const glptx_plan* plan) { return plan ? plan->info().layout.c_str() : nullptr; }
void glptx_release(glptx_plan* plan) { delete plan; }

int glptx_requires_pack(const glptx_plan* plan) {
    if (!plan) return 0;
    const auto& info = plan->info();
    return info.format.pack && info.layout == info.format.layout;
}

CUresult glptx_pack_weights(const glptx_plan* plan, CUdeviceptr b, CUdeviceptr sb, CUdeviceptr w64,
                           CUdeviceptr scales, CUstream stream) {
    if (!glptx_requires_pack(plan) || !b || !sb || !w64 || !scales ||
        ((b | sb | w64 | scales) & 15) || b == w64 || sb == scales || w64 == scales ||
        b == scales || sb == w64)
        return CUDA_ERROR_INVALID_VALUE;
    int n = plan->shape.n, k = plan->shape.k;
    void* params[] = {&b, &sb, &w64, &scales, &n, &k};
    const auto kernel = plan->packer();
    const unsigned panels = 1 + (k-1)/kernel->format.panel_k;
    return cuLaunchKernel(kernel->module->pack, n / kernel->format.panel_n, panels, 1, 256, 1, 1, 0, stream, params, nullptr);
}

// Keep pre-existing clients from silently submitting row-major data to a W64 module.
int glptx_bind(const glptx_plan* plan, const glptx_buffers* b, glptx_call** call) {
    if (glptx_requires_pack(plan)) {
        error = "Use glptx_pack_weights and glptx_bind_prepared for W64";
        return -1;
    }
    return glptx_bind_prepared(plan, b, call);
}

int glptx_bind_prepared(const glptx_plan* plan, const glptx_buffers* b, glptx_call** call) {
    return glptx_bind_workspace(plan, b, 0, 0, call);
}

size_t glptx_workspace_bytes(const glptx_plan* plan) {
    if (!plan) return 0;
    if (const auto* p = plan->resolved()) return p->scratch_bytes;
    return plan->scratch_bytes;
}

static bool valid_buffers(const glptx_plan* p, const glptx_buffers* b, CUdeviceptr scratch, size_t bytes) {
    if (!p || !p->shape.m || !b) return false;
    if (!aligned(*b, p->info().format.has_alpha)) return false;
    if (!p->warmup && !p->scratch_bytes) return true;
    const size_t need = glptx_workspace_bytes(p);
    return !need || (scratch && !(scratch & 15) && bytes >= need);
}

int glptx_bind_workspace(const glptx_plan* plan, const glptx_buffers* b, CUdeviceptr scratch,
                         size_t bytes, glptx_call** call) {
    return setup([&] {
        require(call && valid_buffers(plan,b,scratch,bytes), "Expected aligned PTX buffers and sufficient reduction workspace");
        *call = new glptx_call(require_ready(*plan), *b, scratch);
    });
}
void glptx_unbind(glptx_call* call) { delete call; }

CUresult glptx_launch(const glptx_call* call, CUstream stream) {
    return call ? call->submit(stream) : CUDA_ERROR_INVALID_VALUE;
}

CUresult glptx_gemm(const glptx_plan* plan, const glptx_buffers* b, CUstream stream) {
    if (glptx_requires_pack(plan))
        return CUDA_ERROR_INVALID_VALUE;
    return glptx_gemm_prepared(plan, b, stream);
}

CUresult glptx_gemm_prepared(const glptx_plan* plan, const glptx_buffers* b, CUstream stream) {
    return glptx_gemm_workspace(plan, b, 0, 0, stream);
}

static CUresult submit_gemm(const glptx_plan& plan, const glptx_buffers& b, CUdeviceptr scratch,
                            CUstream stream) {
    auto* p = plan.resolved();
    if (!p) p = plan.warmup->measure(plan.bucket_m, b, stream, scratch);
    return submit(*p, b, stream, false, scratch);
}

CUresult glptx_gemm_workspace(const glptx_plan* plan, const glptx_buffers* b,
                              CUdeviceptr scratch, size_t bytes, CUstream stream) {
    if (!valid_buffers(plan,b,scratch,bytes)) return CUDA_ERROR_INVALID_VALUE;
    return launch_checked([&] { return submit_gemm(*plan, *b, scratch, stream); });
}

#include "activation.h"

const char* glptx_tuning_results(const glptx_dispatch* d, const glptx_quant* q) {
    static thread_local std::string result;
    if (setup([&] {
        result = json{{"dense", d ? d->tuner->results() : json::object()},
                      {"activation_quant", q ? q->tuner.results() : json::object()}}.dump();
    })) return nullptr;
    return result.c_str();
}

int glptx_has_quantizer(const glptx_dispatch* d) {
    return d && d->quant_profile != nullptr;
}

int glptx_load_quantizer(const glptx_dispatch* d, glptx_quant** out) {
    return setup([&] {
        require(d && d->quant_profile && out, "No compatible activation quantization profile");
        *out = new glptx_quant(*d, *d->quant_profile);
    });
}

void glptx_release_quantizer(glptx_quant* q) { delete q; }

int glptx_quantize_can_fuse(const glptx_quant* q, int m, int stride, int k, int mode,
                            CUdeviceptr x, CUdeviceptr out) {
    return q && std::visit([&](const auto& f) {
        return f.can_fuse({m,stride,k},mode,x,out);
    }, q->primary->adapter);
}

CUresult glptx_quantize(const glptx_quant* q, int m, int stride, int k, int mode,
                        CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales, CUdeviceptr meta,
                        CUdeviceptr scratch, CUstream stream) {
    return glptx_quantize_for_gemm(q,m,stride,k,mode,x,out,scales,meta,scratch,0,stream);
}

int glptx_can_fuse_alpha(const glptx_dispatch* d) {
    return d && d->quantizer && d->quantizer->layout.fuse_alpha &&
           d->quant_profile->at("abi") == d->quantizer->layout.abi;
}

static CUresult submit_quant(const glptx_quant& q, int m, int stride, int k, int mode,
                             const QuantArgs& args, CUstream stream) {
    const bool dynamic = args.scratch || (mode & GLPTX_DYNAMIC_SCALE);
    mode &= ~GLPTX_DYNAMIC_SCALE;
    const ActivationKey key{m,stride,k,mode,dynamic,args.weight != 0,(args.x & 15) == 0};
    // Check format-specific alignment, scaling and scratch requirements once.
    if (!std::visit([&](const auto& f) { return f.valid(key,args); }, q.primary->adapter))
        return CUDA_ERROR_INVALID_VALUE;
    auto launch = [&](const QuantKernel& v, CUstream st, const QuantArgs& data) {
        return std::visit([&](const auto& f) { return f.run(key, data, st); }, v.adapter);
    };
    auto* kernel = q.resolve(key, stream, args, launch);
    kernel->ensure(stream);
    return launch(*kernel, stream, args);
}

CUresult glptx_rmsnorm_quantize(const glptx_quant* q, int m, int k, int unit_offset, float epsilon,
                                CUdeviceptr x, CUdeviceptr gamma, CUdeviceptr out, CUdeviceptr scales,
                                CUdeviceptr input_scale, CUdeviceptr residual, CUdeviceptr updated, CUstream stream) {
    if (!q || !std::holds_alternative<rms::Quant>(q->primary->adapter) || m <= 0 || k <= 0 ||
        unsigned(unit_offset) > 1 || !std::isfinite(epsilon) || epsilon <= 0 || !x || !gamma ||
        !out || !scales || bool(residual) != bool(updated))
        return CUDA_ERROR_INVALID_VALUE;
    const int mode = unit_offset + (residual ? 2 : 0);
    return launch_checked([&] {
        return submit_quant(*q, m, k, k, mode, {x,out,scales,input_scale,0,0,gamma,residual,updated,epsilon}, stream);
    });
}

CUresult glptx_rmsnorm_submit(const void* packet, size_t size) {
    if (!packet || size != sizeof(glptx_rmsnorm_args)) return CUDA_ERROR_INVALID_VALUE;
    glptx_rmsnorm_args a;
    std::memcpy(&a, packet, sizeof a);
    return glptx_rmsnorm_quantize(a.quant, a.m, a.k, a.unit_offset, a.epsilon, a.x, a.gamma,
                                   a.out, a.scales, a.input_scale, a.residual, a.updated, a.stream);
}

CUresult glptx_quantize_for_gemm(const glptx_quant* q, int m, int stride, int k, int mode,
                                 CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales,
                                 CUdeviceptr meta, CUdeviceptr scratch, CUdeviceptr weight, CUstream stream) {
    if (!q || mode < 0 || (mode & ~GLPTX_DYNAMIC_SCALE) >= 16 || !x || !out || !scales || m <= 0 || stride <= 0 || k <= 0)
        return CUDA_ERROR_INVALID_VALUE;
    return launch_checked([&] {
        return submit_quant(*q,m,stride,k,mode,{x,out,scales,meta,scratch,weight},stream);
    });
}

// Dense forward uses the same plan and quantizer as the two standalone APIs.
// Keep the real M here. Bucket representatives only select the kernel.
namespace glptx_detail {
struct DenseScratch {
    size_t scales, meta, workspace;

    explicit DenseScratch(const glptx_plan& plan) {
        const auto& f = plan.info().format;
        const size_t m = plan.shape.m, k = plan.shape.k;
        const size_t multiple = f.activation.scale_row_multiple;
        const size_t rows = (m + multiple - 1) / multiple * multiple;
        auto align = [](size_t n) { return (n + 15) & ~size_t(15); };
        scales = align(m * k * f.activation.activation_bits / 8);
        meta = scales + align(rows * f.activation.scale_bytes(k));
        // Dynamic global scaling needs one FP32 alpha and one amax accumulator.
        workspace = meta + (f.has_alpha ? 16 : 0);
    }
};
} // namespace glptx_detail

size_t glptx_dense_scratch_bytes(const glptx_plan* plan) {
    if (!plan || !plan->shape.m) return 0;
    return DenseScratch(*plan).workspace + glptx_workspace_bytes(plan);
}

CUresult glptx_dense_forward(const glptx_plan* plan, const glptx_quant* q, int stride, int mode,
        CUdeviceptr x, CUdeviceptr b, CUdeviceptr sb, CUdeviceptr weight, CUdeviceptr input_scale,
        CUdeviceptr alpha, CUdeviceptr out, CUdeviceptr scratch, size_t bytes, CUstream stream) {
    if (!plan || !plan->shape.m || !q || !x || stride <= 0 || !scratch || (scratch & 15) || mode < 0 || mode >= 16 ||
        &q->format != &plan->info().format.activation || q->primary->ctx != plan->info().ctx)
        return CUDA_ERROR_INVALID_VALUE;

    const DenseScratch offsets(*plan);
    if (bytes < offsets.workspace) return CUDA_ERROR_INVALID_VALUE;
    const auto workspace = scratch + offsets.workspace;
    const size_t available = bytes - offsets.workspace;
    CUdeviceptr meta = input_scale, amax = 0;
    if (weight) {
        if (input_scale || alpha) return CUDA_ERROR_INVALID_VALUE;
        mode |= GLPTX_DYNAMIC_SCALE;
        meta = alpha = scratch + offsets.meta;
        amax = meta + sizeof(float);
    } else if (bool(input_scale) != bool(alpha)) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    const glptx_buffers args{scratch, b, scratch + offsets.scales, sb, alpha, out};
    if (!valid_buffers(plan, &args, workspace, available)) return CUDA_ERROR_INVALID_VALUE;
    const auto s = plan->shape;
    const QuantArgs data{x, args.a, args.a_scales, meta, amax, weight};
    return launch_checked([&] {
        const auto status = submit_quant(*q, s.m, stride, s.k, mode, data, stream);
        if (status != CUDA_SUCCESS) return status;
        return submit_gemm(*plan, args, workspace, stream);
    });
}

// The packet form amortizes foreign-function argument conversion. Decode with
// memcpy because callers may pass byte storage without C++ object alignment.
CUresult glptx_gemm_submit(const void* packet, size_t size) {
    if (!packet || size != sizeof(glptx_gemm_args)) return CUDA_ERROR_INVALID_VALUE;
    glptx_gemm_args a;
    std::memcpy(&a, packet, sizeof a);
    return glptx_gemm_workspace(a.plan, &a.buffers, a.scratch, a.bytes, a.stream);
}

CUresult glptx_dense_submit(const void* packet, size_t size) {
    if (!packet || size != sizeof(glptx_dense_args)) return CUDA_ERROR_INVALID_VALUE;
    glptx_dense_args a;
    std::memcpy(&a, packet, sizeof a);
    return glptx_dense_forward(a.plan,a.quant,a.stride,a.mode,a.x,a.b,a.sb,a.weight,
                               a.input_scale,a.alpha,a.out,a.scratch,a.bytes,a.stream);
}

#include "attention.h"

int glptx_attn_open(const char* manifest_path, glptx_attn** out) {
    return glptx_attn_open_tuned(manifest_path, nullptr, out);
}

int glptx_attn_open_tuned(const char* manifest_path, const char* mode, glptx_attn** out) {
    return setup([&] {
        require(out != nullptr, "Missing attention output handle");
        *out = nullptr;
        auto ptr = glptx_detail::open_attention_manifest(manifest_path, mode, false);
        *out = ptr.release();
    });
}

int glptx_attn_open_for_tuning(const char* manifest_path, const char* mode, glptx_attn** out) {
    return setup([&] {
        require(out != nullptr, "Missing attention output handle");
        require(tune::mode(mode) != tune::Mode::Disabled, "Enable fast or max for attention retuning");
        *out = nullptr;
        auto ptr = glptx_detail::open_attention_manifest(manifest_path, mode, true);
        *out = ptr.release();
    });
}

int glptx_attn_set_autotune(glptx_attn* attn, const char* mode) {
    return setup([&] {
        require(attn != nullptr, "Missing PTX attention handle");
        attn->options->policy.store(tune::mode(mode));
    });
}

int glptx_attn_set_allocator(glptx_attn* attn, glptx_alloc_fn alloc, glptx_free_fn release) {
    return setup([&] {
        require(attn && alloc && release, "Missing PTX attention allocator callbacks");
        std::scoped_lock guard(attn->writer, attn->options->allocator_mutex);
        attn->options->alloc = alloc;
        attn->options->release = release;
    });
}

const char* glptx_attn_tuning_results(const glptx_attn* attn) {
    static thread_local std::string result;
    if (setup([&] {
        result = (attn ? attn->tuner.results() : json::object()).dump();
    })) return nullptr;
    return result.c_str();
}

void glptx_attn_close(glptx_attn* attn) {
    delete attn;
}

CUresult glptx_attn_submit(const void* packet, size_t size) {
    if (!packet || size != sizeof(glptx_attn_args)) return CUDA_ERROR_INVALID_VALUE;
    glptx_attn_args a;
    std::memcpy(&a, packet, sizeof a);
    if (!a.attn) return CUDA_ERROR_INVALID_VALUE;
    return launch_checked([&] { return a.attn->launch(a); });
}
