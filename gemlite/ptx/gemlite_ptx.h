// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

#include <cuda.h>
#define GLPTX_API __attribute__((visibility("default")))

#ifdef __cplusplus
extern "C" {
#endif

// All dense formats use BF16 output. For MXFP4, K is a multiple of 64,
// A is [M,K/2] E2M1, low nibble first. A scales are [K/64,round_up(M,128),2]
// in lane order with consecutive E8M0 pairs. Pass null alpha.
// For MXFP8, A is [M,K] E4M3, a_scales
// is [K/32, round_up(M,128)] in lane order and alpha must be null.
// W64 inputs use the layout returned by glptx_pack_weights.
// Channel and block FP8 use row-major E4M3 A[M,K], B[N,K] and null alpha.
// Channel uses FP32 scales [M,1] and [N,1], K divisible by 32.
// Block uses FP32 scales [M,K/128] and [K/128,ceil(N/128)], K divisible by 128.
// Dense NVFP4 -> BF16. All addresses are 16-byte aligned device pointers.
// A [M,K/2] and B [N,K/2] store consecutive E2M1 pairs, low nibble first.
// A scales [M,K/16] and B scales [K/16,N] store E4M3. All four are row-major.
// alpha points to one FP32 scalar. C [M,N] is row-major BF16, disjoint from inputs.
typedef struct {
    CUdeviceptr a, b, a_scales, b_scales, alpha, c;
} glptx_buffers;

typedef struct glptx_plan glptx_plan;
typedef struct glptx_call glptx_call;

// ABI capabilities are checked once when the manifest or direct PTX is
// opened. The returned format belongs to the plan. Dtypes are PTX names.
typedef struct {
    const char *abi, *scale_dtype, *output_dtype, *acc_dtype;
    int activation_bits, weight_bits, group_size, has_alpha, k_alignment, scale_row_multiple;
} glptx_format;
GLPTX_API const glptx_format* glptx_plan_format(const glptx_plan* plan);
GLPTX_API const char* glptx_plan_operation(const glptx_plan* plan);

// Resolve and validate the architecture under the supplied kernels directory.
// The driver must be initialized. Returns a borrowed process-lifetime string,
// or NULL on failure. Use the returned directory name to locate the bundle.
GLPTX_API const char* glptx_architecture(const char* kernels, int ordinal);

// Open a dense or activation manifest once per CUDA context and file.
// Standalone activation dispatches only support the quantizer API.
// Resolve dense plans on that context before graph capture. Concurrent
// resolves are safe. M=0 requests a packing-only plan.
// Returns a borrowed plan valid until close, or NULL on error (glptx_error).
// Never glptx_release a borrowed plan. Finish all users before calling close.
typedef struct glptx_dispatch glptx_dispatch;
GLPTX_API int glptx_open(const char* path, glptx_dispatch** dispatch);
// Scope the profile and kernel choices to one declared operation.
GLPTX_API int glptx_open_operation(const char* path, const char* operation, glptx_dispatch** dispatch);
// Null mode reads GEMLITE_PTX_AUTOTUNE once at open (fast by default).
// Run uncached GEMMs before graph capture. Pass "none" for manifest routing.
GLPTX_API int glptx_open_tuned(const char* path, const char* operation, const char* mode, glptx_dispatch** out);
// Use the manifest's ordered K reductions for both saved winners and live tuning.
GLPTX_API int glptx_open_ordered(const char* path, const char* operation, const char* mode,
                                 int retune, glptx_dispatch** out);
// Offline dispatch. Ignore saved choices and M buckets for dense and activation
// measurements, without changing inference handles or writing any files.
GLPTX_API int glptx_open_for_tuning(const char* path, const char* operation, const char* mode, glptx_dispatch** out);
// Set the mode before resolving a plan. Changing it affects subsequent
// resolutions and quantizer calls. Existing GEMM plans and bindings stay
// fixed. Resolve again and warm up before capturing a different winner.
GLPTX_API int glptx_set_autotune(glptx_dispatch* dispatch, const char* mode);
// Optional stream-aware allocator for temporary tuning buffers.
// Install before resolving plans or loading a quantizer. Keep callbacks live
// until all handles are released. Return zero on allocation failure.
typedef CUdeviceptr (*glptx_alloc_fn)(size_t bytes, CUstream stream, int device);
typedef void (*glptx_free_fn)(CUdeviceptr ptr);
GLPTX_API int glptx_set_allocator(glptx_dispatch*, glptx_alloc_fn, glptx_free_fn);
GLPTX_API const glptx_plan* glptx_resolve(glptx_dispatch* dispatch, int m, int n, int k);
// Variable shapes: acquire an owned plan without pinning it in the dispatch.
// The dispatch still shares bucket decisions and modules. Use glptx_release
// when done. As with glptx_load, retain modules for outstanding graph uses.
GLPTX_API glptx_plan* glptx_acquire(glptx_dispatch* dispatch, int m, int n, int k);
// Rebuild a launch plan during capture from a resident module and a known
// choice. Returns NULL on a miss. Same ownership as glptx_acquire.
GLPTX_API glptx_plan* glptx_acquire_cached(glptx_dispatch* dispatch, int m, int n, int k);
// Lookup before packing. The returned string belongs to the dispatch.
GLPTX_API const char* glptx_dispatch_layout(const glptx_dispatch* dispatch);
GLPTX_API void glptx_close(glptx_dispatch* dispatch);

// MXFP4 uses the same BF16 and FP16 activation modes as NVFP4 below.
// Logical width (stride/2 for gated modes) <= K. M*K/2 output bytes and
// round_up(M,128)*K/32 scale bytes. No meta or scratch is needed.
// MXFP8 uses the same modes and logical width rule, M*K E4M3 bytes,
// round_up(M,128)*K/32 scale bytes, and null meta, scratch and weight.
// NVFP4 activation_quant profile. A nonzero scratch address points to
// four private bytes and requests dynamic scaling (meta is written). With
// scratch=0, meta is the supplied FP32 multiplier unless the caller sets
// GLPTX_DYNAMIC_SCALE for fused decode. Inputs are contiguous.
// mode: BF16 0..7 or FP16 8..15. The low bits select none, silu, gelu,
// gelu_tanh, relu2, silu_and_mul, gelu_and_mul, gelu_tanh_and_mul.
// Output sizes: M*K/2 bytes and round_up(M,16)*K/16 E4M3 scale bytes.
typedef struct glptx_quant glptx_quant;
enum { GLPTX_DYNAMIC_SCALE = 16 };
// Test the input and output addresses before omitting dynamic scratch.
// The normal dimension and buffer checks still apply to every launch.
static inline int glptx_quantize_fused(int m, int stride, int k, int mode,
                                       CUdeviceptr x, CUdeviceptr out) {
    return stride == k && !(mode & 7) && !(x & 15) && !(out & 3) &&
           m > 0 && k > 0 && (long long)m * k <= 8192;
}

// The old inline helper describes the original ABI. Query the loaded module
// for the actual fused limit before allocating reduction scratch.
GLPTX_API int glptx_quantize_can_fuse(const glptx_quant* q, int m, int stride, int k, int mode,
                                      CUdeviceptr x, CUdeviceptr out);
GLPTX_API int glptx_has_quantizer(const glptx_dispatch* dispatch);
GLPTX_API int glptx_load_quantizer(const glptx_dispatch* dispatch, glptx_quant** out);
// Measured cache misses with median GPU microseconds. The JSON snapshot
// is valid until the next call on this thread. Either handle may be null.
GLPTX_API const char* glptx_tuning_results(const glptx_dispatch* dispatch, const glptx_quant* quant);
GLPTX_API void glptx_release_quantizer(glptx_quant* quant);
GLPTX_API CUresult glptx_quantize(const glptx_quant* quant, int m, int stride, int k, int mode,
                                  CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales, CUdeviceptr meta,
                                  CUdeviceptr scratch, CUstream stream);

// RMSNorm activation bundles only. BF16 X[M,K], gamma[K], optional BF16 residual
// and updated sum [M,K]. Pass updated=residual for in-place addition. All
// other buffers are disjoint. Output and scale layouts match the dense GEMM.
// Only calibrated NVFP4 requires input_scale (an FP32 device multiplier).
// unit_offset=1 applies (1 + gamma) in FP32.
GLPTX_API CUresult glptx_rmsnorm_quantize(const glptx_quant* q, int m, int k, int unit_offset, float epsilon,
                                CUdeviceptr x, CUdeviceptr gamma, CUdeviceptr out, CUdeviceptr scales,
                                CUdeviceptr input_scale, CUdeviceptr residual, CUdeviceptr updated, CUstream stream);
// Packed equivalent of glptx_rmsnorm_quantize for FFI callers.
typedef struct {
    const glptx_quant* quant;
    int m, k, unit_offset;
    float epsilon;
    CUdeviceptr x, gamma, out, scales, input_scale, residual, updated;
    CUstream stream;
} glptx_rmsnorm_args;
GLPTX_API CUresult glptx_rmsnorm_submit(const void* packet, size_t size);

// Optional dynamic-only path. With a non-null FP32 weight multiplier,
// meta receives the final GEMM alpha, (1/weight) * (1/activation multiplier).
GLPTX_API int glptx_can_fuse_alpha(const glptx_dispatch* dispatch);
GLPTX_API CUresult glptx_quantize_for_gemm(const glptx_quant* q, int m, int stride, int k, int mode,
                                          CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales,
                                          CUdeviceptr meta, CUdeviceptr scratch, CUdeviceptr weight,
                                          CUstream stream);

// One-shot calls return independent plans. Release each with glptx_release.
// Keep a dispatch open with glptx_open to reuse measurements across resolves.
// Use a current CUDA context. Load a trusted manifest.json or one aligned PTX.
// Loading uses the dispatch policy, validates the ABI and JITs once per live module.
// Setup calls return zero on success. glptx_error() is thread-local.
GLPTX_API int glptx_load(const char* path, int m, int n, int k, glptx_plan** plan);
// Set up the weight format before M is known. This handle only supports
// layout queries, packing and release. Use glptx_load for each GEMM shape.
GLPTX_API int glptx_load_packer(const char* path, int n, int k, glptx_plan** plan);
GLPTX_API const char* glptx_layout(const glptx_plan* plan);
GLPTX_API const char* glptx_error(void);
// A null plan returns NULL from string and format queries and zero from
// numeric queries. A null bound launch returns CUDA_ERROR_INVALID_VALUE.
// The ID is empty until the first real GEMM for an untuned shape. No input or output
// pointers are retained by a plan after measuring the candidates.
GLPTX_API const char* glptx_id(const glptx_plan* plan);
// M used for lookup only. All operands and launch geometry use the requested M.
GLPTX_API int glptx_bucket_m(const glptx_plan* plan);
GLPTX_API void glptx_release(glptx_plan* plan);

// Query once when loading a plan. W64 kernels require a one-time rearrangement
// of B and B scales before binding. For MXFP4 pass row-major packed E2M1
// [N,K/2] with E8M0 [N,K/32]. For MXFP8 pass row-major E4M3
// [N,K] and E8M0 [N,K/32]. Outputs have the same byte counts.
// For NVFP4, Supply two disjoint output buffers of
// N*K/2 and N*K/16 bytes, separate from the two GemLite source buffers.
// Use the packed addresses in glptx_buffers.b and .b_scales thereafter.
// W64 weights are reusable for all W64 plans with the same N and K.
GLPTX_API int glptx_requires_pack(const glptx_plan* plan);
GLPTX_API CUresult glptx_pack_weights(const glptx_plan* plan, CUdeviceptr b, CUdeviceptr sb, CUdeviceptr w64,
                           CUdeviceptr scales, CUstream stream);
// Quantize contiguous FP16/BF16 X[M,stride] and multiply by prepared weights.
// Use a dense plan and its matching quantizer on their original CUDA context.
// Mode is 0..15 as above. For dynamic NVFP4 pass only the weight multiplier.
// For calibrated NVFP4 pass input_scale and the final GEMM alpha instead.
// For local scales pass zero for all three. Out is BF16[M,N]. Scratch must
// be 16-byte aligned, disjoint and live through execution. Query again after
// warmup for the winning kernel's size. Use glptx_gemm_workspace for packed A.
GLPTX_API size_t glptx_dense_scratch_bytes(const glptx_plan* plan);
GLPTX_API CUresult glptx_dense_forward(const glptx_plan* plan, const glptx_quant* quant,
        int stride, int mode, CUdeviceptr x, CUdeviceptr b, CUdeviceptr sb, CUdeviceptr weight,
        CUdeviceptr input_scale, CUdeviceptr alpha, CUdeviceptr out,
        CUdeviceptr scratch, size_t bytes, CUstream stream);

// Equivalent single-packet entry point. The packet is copied on submission.
typedef struct {
    const glptx_plan* plan;
    const glptx_quant* quant;
    int stride, mode;
    CUdeviceptr x, b, sb, weight, input_scale, alpha, out, scratch;
    size_t bytes;
    CUstream stream;
} glptx_dense_args;
GLPTX_API CUresult glptx_dense_submit(const void* packet, size_t size);

// Single-packet glptx_gemm_workspace for already quantized activations.
typedef struct {
    const glptx_plan* plan;
    glptx_buffers buffers;
    CUdeviceptr scratch;
    size_t bytes;
    CUstream stream;
} glptx_gemm_args;

GLPTX_API CUresult glptx_gemm_submit(const void* packet, size_t size);

// Both binding APIs require a winner. If glptx_id is empty, run
// glptx_gemm_workspace once with real buffers outside CUDA graph capture.
// Use these workspace-free forms only when glptx_workspace_bytes returns zero.
GLPTX_API int glptx_bind_prepared(const glptx_plan* plan, const glptx_buffers* buffers, glptx_call** call);
GLPTX_API CUresult glptx_gemm_prepared(const glptx_plan* plan, const glptx_buffers* buffers, CUstream stream);

// Hold one layer's prepared W64 buffers fixed and vary activations and output.
// The binding retains the module. Keep the two device buffers live and
// immovable until all launches and graph replays have completed.
typedef struct glptx_weights glptx_weights;
GLPTX_API int glptx_bind_weights(const glptx_plan* plan, CUdeviceptr b, CUdeviceptr sb, glptx_weights** out);
GLPTX_API CUresult glptx_launch_weights(const glptx_weights* weights, CUdeviceptr a, CUdeviceptr sa,
                               CUdeviceptr alpha, CUdeviceptr c, CUstream stream);
GLPTX_API void glptx_unbind_weights(glptx_weights* weights);

// Stream-K and cross-CTA split-K use a caller-owned, 16-byte aligned,
// nonaliasing workspace. Query before the first call (maximum for tuning)
// and again after selection (winner only). Pass zero for both when unused.
// Bindings retain addresses, so keep workspace live for all graph replays.
GLPTX_API size_t glptx_workspace_bytes(const glptx_plan*);
GLPTX_API int glptx_bind_workspace(const glptx_plan*, const glptx_buffers*, CUdeviceptr scratch,
                                  size_t bytes, glptx_call**);
GLPTX_API CUresult glptx_gemm_workspace(const glptx_plan*, const glptx_buffers*, CUdeviceptr scratch,
                                       size_t bytes, CUstream);
GLPTX_API CUresult glptx_launch_weights_workspace(const glptx_weights*, CUdeviceptr a, CUdeviceptr sa,
        CUdeviceptr alpha, CUdeviceptr c, CUdeviceptr scratch, size_t bytes, CUstream);

// Original two-dimensional layout only. These reject W64 plans.
GLPTX_API CUresult glptx_gemm(const glptx_plan* plan, const glptx_buffers* buffers, CUstream stream);

// Direct path. Bind once outside timing, then call glptx_launch on the same
// context. Keep buffers and the bound call alive through replay and completion.
GLPTX_API int glptx_bind(const glptx_plan* plan, const glptx_buffers* buffers, glptx_call** call);
GLPTX_API CUresult glptx_launch(const glptx_call* call, CUstream stream);
GLPTX_API void glptx_unbind(glptx_call* call);

// Paged BF16 attention (head_dim=128) with deterministic sequential Split-K.
typedef struct glptx_attn glptx_attn;

typedef struct {
    const glptx_attn* attn;
    CUdeviceptr q, k_cache, v_cache, out;
    CUdeviceptr cu_seqlens_q, seq_lens, block_table;
    CUdeviceptr partial_o, partial_lse;
    int num_seqs, total_q_tokens, max_q_len, max_kv_len;
    int h_q, h_kv, page_size, window_size, is_causal;
    int max_splits, kv_pool_blocks;
    int force_kernel;  // -1 = manifest/auto, 0..4 = explicit kernel id
    int force_splits;  // <=0 = manifest/auto, >0 = explicit split count
    int force_reduce;  // -1 = manifest/auto, 0 = c1, 1 = c2
    float scale_log2e;
    float v_scale;
    unsigned long long sq_tok, sq_head, so_tok, so_head;
    unsigned long long sk_blk, sk_pos, sk_head;
    unsigned long long sv_blk, sv_pos, sv_head;
    unsigned long long sbt_seq;
    CUstream stream;
} glptx_attn_args;

GLPTX_API int glptx_attn_open(const char* manifest_path, glptx_attn** out);
GLPTX_API int glptx_attn_open_tuned(const char* manifest_path, const char* mode, glptx_attn** out);
GLPTX_API int glptx_attn_open_for_tuning(const char* manifest_path, const char* mode, glptx_attn** out);
GLPTX_API int glptx_attn_set_autotune(glptx_attn* attn, const char* mode);
GLPTX_API int glptx_attn_set_allocator(glptx_attn* attn, glptx_alloc_fn alloc, glptx_free_fn release);
GLPTX_API const char* glptx_attn_tuning_results(const glptx_attn* attn);
GLPTX_API void glptx_attn_close(glptx_attn* attn);
GLPTX_API CUresult glptx_attn_submit(const void* packet, size_t size);

#ifdef __cplusplus
}
#endif
