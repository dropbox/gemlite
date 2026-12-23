# SPDX-License-Identifier: Apache-2.0
# Written by Dr. Hicham Badri @Mobius Labs GmbH - 2025

import torch, triton, math
import triton.language as tl
from triton.language.extra import libdevice
from triton.runtime import driver
from ..dtypes import *

GEMLITE_USE_NATIVE_ATOMIC_BFP16 = True
GPU_COMPUTE_CAPABILITY = torch.cuda.get_device_capability()[0]

# TMA descriptors require a global memory allocation
from typing import Optional
def alloc_fn(size: int, alignment: int, stream: Optional[int]):
    return torch.empty(size, device="cuda", dtype=torch.int8)
triton.set_allocator(alloc_fn)


@triton.jit
def tile_mask(rows, cols, height, width, EVEN_ROWS: tl.constexpr, EVEN_COLS: tl.constexpr):
    """Omit each bounds check independently for full tiles."""
    if EVEN_ROWS and EVEN_COLS:
        return None
    elif EVEN_ROWS:
        return tl.broadcast_to(cols[None, :] < width, (rows.shape[0], cols.shape[0]))
    elif EVEN_COLS:
        return tl.broadcast_to(rows[:, None] < height, (rows.shape[0], cols.shape[0]))
    else:
        return (rows[:, None] < height) & (cols[None, :] < width)


@triton.constexpr_function
def is_gated_activation(name):
    return name in ("silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul")


@triton.jit
def pre_activation_function(x, pre_activation: tl.constexpr, up_ptrs=None, mask=None):
    """Apply the activation in FP32, rounding once before quantization."""
    gate = x.to(tl.float32)
    if pre_activation == "none":
        y = gate
    elif pre_activation == "silu" or pre_activation == "silu_and_mul":
        y = gate * tl.sigmoid(gate)
    elif pre_activation == "gelu" or pre_activation == "gelu_and_mul":
        y = 0.5 * gate * (1.0 + tl.erf(gate * 0.7071067811865476))
    elif pre_activation == "gelu_tanh" or pre_activation == "gelu_tanh_and_mul":
        inner = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
        y = 0.5 * gate * (1.0 + libdevice.tanh(inner))
    elif pre_activation == "relu2":
        positive = tl.maximum(gate, 0.)
        y = positive * positive
    else:
        tl.static_assert(False, "Unsupported pre_activation")
    if is_gated_activation(pre_activation):
        up = tl.load(up_ptrs, mask=mask, other=None if mask is None else 0.)
        y = y * up.to(tl.float32)
    return y.to(x.dtype)


@triton.jit
def load_ptr(ptrs, mask, eviction_policy, apply_mask: tl.constexpr, other=0.):
    if apply_mask:
        return tl.load(ptrs, mask=mask, other=other, eviction_policy=eviction_policy)
    else:
        return tl.load(ptrs, eviction_policy=eviction_policy)


@triton.jit
def group_mask(group, cols, num_groups, n, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr):
    """Group indices can be scalar or a column of per-element indices."""
    if EVEN_K and EVEN_N:
        return None
    elif EVEN_K:
        return cols[None, :] < n
    elif EVEN_N:
        return group < num_groups
    else:
        return (group < num_groups) & (cols[None, :] < n)


@triton.jit
def load_block_scales(a_ptrs, b_ptr, rows, m, group, num_groups, eviction_policy: tl.constexpr,
                      EVEN_M: tl.constexpr, EVEN_K: tl.constexpr):
    """One activation scale per row and one weight scale per block."""
    if EVEN_K:
        a = load_ptr(a_ptrs, rows < m, eviction_policy, not EVEN_M)
        b = tl.load(b_ptr, eviction_policy=eviction_policy)
    else:
        valid = group < num_groups
        mask = valid if EVEN_M else (rows < m) & valid
        a = tl.load(a_ptrs, mask=mask, other=0., eviction_policy=eviction_policy)
        b = tl.load(b_ptr, mask=valid, other=0., eviction_policy=eviction_policy)
    return a, b


@triton.jit
def swizzle_tile_v1(pid, M, N, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    grid_m     = tl.cdiv(M, BLOCK_SIZE_M)
    grid_n     = tl.cdiv(N, BLOCK_SIZE_N)
    width      = GROUP_SIZE_M * grid_n
    group_id   = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_SIZE_M, GROUP_SIZE_M)
    pid_m      = group_id * GROUP_SIZE_M + (pid % group_size)
    pid_n      = (pid % width) // group_size
    return pid_m, pid_n

@triton.jit
def swizzle_tile_v2(pid, M, N, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    grid_m     = tl.cdiv(M, BLOCK_SIZE_M)
    grid_n     = tl.cdiv(N, BLOCK_SIZE_N)
    width      = GROUP_SIZE_M * grid_m
    group_id   = pid // width
    group_size = tl.minimum(grid_n - group_id * GROUP_SIZE_M, GROUP_SIZE_M)
    pid_n      = group_id * GROUP_SIZE_M + (pid % group_size)
    pid_m      = (pid % width) // group_size
    return pid_m, pid_n

@triton.jit
def swizzle_tile_v3(pid, M, N, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    pid_m  = pid % tl.cdiv(M, BLOCK_SIZE_M)
    pid_n  = pid // tl.cdiv(M, BLOCK_SIZE_M)
    grid_m = tl.cdiv(M, BLOCK_SIZE_M)
    grid_n = tl.cdiv(N, BLOCK_SIZE_N)
    return tl.swizzle2d(pid_m, pid_n, grid_m, grid_n, GROUP_SIZE_M)

@triton.jit
def swizzle_tile_persistent(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M: tl.constexpr): 
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n

swizzle_tile = swizzle_tile_v1

@triton.jit
def linear_tile(pid, M, N, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    pid_m = pid % tl.cdiv(M, BLOCK_SIZE_M)
    pid_n = pid // tl.cdiv(M, BLOCK_SIZE_M)
    return pid_m, pid_n

@triton.jit
def dequantize(
    b,
    scales,
    zeros,
    q_shift,
    meta_dtype,
    unpack_mask,
    elements_per_sample: tl.constexpr,
    W_group_mode: tl.constexpr,
    zero_is_scalar: tl.constexpr,
):
    #Unpack
    if(elements_per_sample > 1):
        b = (b >> q_shift) & unpack_mask # int32 -> int32

    if(W_group_mode == 0 and (elements_per_sample > 1 or b.dtype == tl.uint8)):
        b = b.to(meta_dtype)

    if(W_group_mode == 1): #Shift
        b = b.to(meta_dtype) - zeros.to(meta_dtype)

    if(W_group_mode == 2):
        b = b.to(meta_dtype) * scales #Symmetric no shift (Grouped)

    if(W_group_mode == 3): #Asymmetric / Symmetric with shift(Grouped - (b - zeros) * scales)
        #b = (b - zeros) * scales
        if(zero_is_scalar):
            if(zeros.dtype.is_floating()):
                b = (b.to(meta_dtype) - zeros.to(meta_dtype)) * scales
            else:
                b = (b - zeros).to(meta_dtype) * scales
        else:
            b = (b.to(meta_dtype) - zeros) * scales

    if(W_group_mode == 4):
        b = tl.fma(b.to(meta_dtype), scales, zeros) #Asymmetric (Grouped - b*scales + zeros)

    return b

@triton.jit
def atomic_add_cas(ptr, value, Lock, mask=None, sem: tl.constexpr = "release"):    
    while tl.atomic_cas(Lock, 0, 1, sem=sem) == 1:
        pass
    tl.store(ptr, tl.load(ptr, mask=mask) + value, mask=mask)
    tl.debug_barrier()
    tl.atomic_xchg(Lock, 0)

def init_to_zero(name):
    return lambda nargs: nargs[name].zero_()

def next_power_of_2(v):
    return 2 ** int(math.ceil(math.log2(v)))

def is_divisible(dividend, divisor):
    return dividend % divisor == 0

def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"

def gpu_has_more_shared_memory(
    ref_gpus=(
        "a100",
        "h100", "h200", "h20", "h800",
        "b100", "b200", "b300",
        "6000",
    ),
):
    gpu_name = torch.cuda.get_device_properties(0).name.lower()
    return any(g in gpu_name for g in ref_gpus)

def gpu_supports_float16_acc(
    ref_gpus=["5090", "5080", "5070", "5060", 
              "4090", "4080", "4070", "4060",
              "3090", "3080", "3070", "3060",
              "2080", "2070"]
):
    gpu_name = torch.cuda.get_device_properties(0).name.lower()
    return True in [g in gpu_name for g in ref_gpus]

def estimate_shared_memory_per_block(nargs, block_size_m, block_size_n, block_size_k, num_stages, load_scales_as_block):
    if load_scales_as_block:
        return _mx_decode_smem(nargs, block_size_m, block_size_n, block_size_k, num_stages)

    a_sizeof, b_sizeof = nargs['a_sizeof'], nargs['b_sizeof']
    e = nargs['elements_per_sample']
    a_smem = block_size_m * block_size_k * a_sizeof
    if e > 1:
        # INT packed: need packed B + dequantized B for MMA.
        # For 64-bit packed weights (b_sizeof == 8), Triton stages the full (BLOCK_K, BLOCK_N) int64 load tile in smem.
        b_smem = (block_size_k * block_size_n * b_sizeof) if b_sizeof == 8 else ((block_size_k // e) * block_size_n * b_sizeof)
        b_smem += block_size_k * block_size_n * a_sizeof
        estimated_smem = int((a_smem + b_smem) * num_stages * 1.20)
    else:
        # INT unpacked (8-bit): exact formula
        b_smem = block_size_k * block_size_n * b_sizeof
        estimated_smem = (a_smem + b_smem) * max(num_stages - 1, 1)
    return estimated_smem

def gemm_m_bucket(m, input_dtype):
    # MX uses a different search starting at 32. Keep 25-31 separate
    # so the first call in either range cannot dictate the other's tile.
    bucket = get_closest_m(m)
    if is_mx_dtype(input_dtype) and m < 32 and bucket == 32:
        return 31
    return bucket


@triton.jit
def mx_dot_scaled(a, scales_a, a_dtype: tl.constexpr, b, scales_b, b_dtype: tl.constexpr,
                  acc, transposed: tl.constexpr):
    if transposed:
        return tl.dot_scaled(b.T, scales_b, b_dtype, a.T, scales_a, a_dtype, acc.T).T
    return tl.dot_scaled(a, scales_a, a_dtype, b, scales_b, b_dtype, acc)


def mx_config_key(key, a_dtype, use_5d_scales, transposed_dot_scaled):
    # A16W4 and A4W4 NVFP4 share a weight type ID. Their A tiles have
    # different footprints, so do not reuse packed activation configs.
    if key[5] == DType.NVFP4.value * 100 + 4 and a_dtype in ("torch.bfloat16", "torch.float16"):
        key = (*key, a_dtype, use_5d_scales)
    # Existing saved configurations were tuned for the regular operand order.
    return (*key, 'transposed') if transposed_dot_scaled else key


def mx_block_sizes(nargs, bn, bk, warps, use_5d_scales, setting, *, split_k):
    group = nargs['group_size']
    if use_5d_scales:
        # One scale descriptor tile spans 128 columns and four groups.
        return max(bn, 128), max(bk, 4 * group)
    if setting == 'fast':
        # Keep four groups for split-K and wide N tiles to bound the fast
        # search. Smaller GEMM tiles can also use two groups with 2D scales.
        min_k = (4 if split_k or bn > 128 else 2) * group
        packed_a = 2 if nargs['a_ptr'].dtype == torch.uint8 else 1
        bk = min(max(bk, min_k), 256 * warps * packed_a // nargs['a_sizeof'])
    return bn, max(bk, 32 * nargs['elements_per_sample'])


def _mx_decode_smem(nargs, bm, bn, bk, stages):
    packed_a = 2 if nargs['a_ptr'].dtype == torch.uint8 else 1
    a = bm * (bk // packed_a) * nargs['a_sizeof']
    b = bn * (bk // nargs['elements_per_sample']) * nargs['b_sizeof']
    scale_rows = bn if nargs['a_sizeof'] == 2 else bm + bn
    scales = scale_rows * (bk // nargs['group_size'])
    return max((a + b + scales) * max(stages - 1, 1), bm * bn * 2)


def use_mx_weight_only_decode(nargs, kwargs, setting):
    return (setting == 'fast' and not IS_HIP and nargs['M'] <= 128
            and kwargs['load_scales_as_block'] and not kwargs['use_5d_scales']
            and kwargs['channel_scale_mode'] == 0 and nargs['group_size'] == 16
            and nargs['elements_per_sample'] == 2 and nargs['a_ptr'].dtype == torch.bfloat16)


def mx_weight_only_configs(nargs, *, split_k):
    """BF16 inputs with packed FP4 weights and 2D E4M3 scales."""
    m, n, k = nargs['M'], nargs['N'], nargs['K']
    device = nargs['a_ptr'].device.index
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    limit = driver.active.utils.get_device_properties(device)['max_shared_mem']
    bm = min(64, max(16, next_power_of_2(m)))
    # Try narrow column tiles for parallelism and long K tiles to amortize
    # unpacking. Only the 5D descriptor path requires N tiles of at least 128.
    tiles = [(bm, 64, 128, 4, 3), (bm, 128, 128, 4, 3),
             (bm, 64, 256, 4, 3), (bm, 128, 256, 8, 2)]
    if bm == 16:
        tiles.extend([(16, 32, 256, 2, 3), (16, 64, 256, 4, 2)])
    elif bm == 32:
        tiles.extend([(16, 64, 128, 4, 3), (16, 128, 256, 8, 2)])
    else:
        tiles.extend([(16, 64, 128, 4, 4), (32, 64, 256, 4, 3),
                      (32, 128, 128, 4, 4), (64, 128, 128, 8, 4),
                      (64, 256, 128, 8, 3)])
    if m > 64:
        tiles.extend([(64, 128, 128, 4, 4), (128, 128, 128, 8, 3)])
    for bm, bn, bk, warps, stages in tiles:
        while stages > 1 and _mx_decode_smem(nargs, bm, bn, bk, stages) > limit:
            stages -= 1
        blocks = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        parts = (1,)
        if split_k and blocks < sm_count:
            parts = (2, 4) if blocks * 2 < sm_count and k >= 2 * bk else (1, 2, 4)
        for count in parts:
            if count > triton.cdiv(k, bk):
                continue
            params = dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                          GROUP_SIZE_M=8, A_load_order=0, NUM_STAGES=stages)
            if split_k:
                params['SPLIT_K'] = count
            else:
                params.update(a_evict='evict_last', b_evict='evict_first',
                              meta_evict_policy='evict_first')
            yield triton.Config(params, num_warps=warps, num_stages=stages,
                                pre_hook=init_to_zero('c_ptr') if count > 1 else None)


def use_mx_decode_pruner(nargs, kwargs, setting):
    return (setting == 'fast' and not IS_HIP and 32 <= nargs['M'] <= 64
            and kwargs['load_scales_as_block'] and not kwargs['use_5d_scales']
            and kwargs['channel_scale_mode'] == 4 and nargs['group_size'] in (16, 32)
            and nargs['elements_per_sample'] == 2
            and nargs['a_ptr'].dtype in (torch.uint8, torch.float8_e4m3fn))


def prune_mx_decode(configs, nargs, *, split_k):
    """Fast search for row-major MX scales and 4-bit weights, 32-64 rows."""
    m, n, k = nargs['M'], nargs['N'], nargs['K']
    device = nargs['a_ptr'].device.index
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    smem_limit = driver.active.utils.get_device_properties(device)['max_shared_mem']

    # Normalize M and ignore A_load_order, which only the integer kernels use.
    # TMA's N >= 128 constraint does not apply to this scale layout.
    max_bn = max(16, next_power_of_2(n))
    max_bk = max(64, next_power_of_2(k))
    candidates = []
    min_bm, max_bm = (16, 32) if m == 32 else (32, 64)
    for cfg in configs:
        args = cfg.kwargs
        bm = min(max(args['BLOCK_SIZE_M'], min_bm), max_bm)
        bn = next_power_of_2(min(n, args['BLOCK_SIZE_N']))
        bk = max(64, next_power_of_2(min(k, args['BLOCK_SIZE_K'])))
        candidates.append((bm, bn, bk, cfg.num_warps, cfg.num_stages, args.get('SPLIT_K', 1)))

    # Also test long K tiles and more independent output tiles.
    if m == 32:
        candidates.extend([(16, 32, 256, 1, 5, 1), (16, 32, 512, 1, 3, 1),
                           (32, 64, 256, 4, 2, 1), (32, 64, 512, 4, 3, 1),
                           (32, 128, 512, 8, 3, 1)])
    else:
        candidates.extend([(32, 64, 512, 4, 3, 1), (32, 64, 512, 4, 4, 1),
                           (64, 64, 256, 4, 2, 1), (64, 64, 512, 4, 3, 1),
                           (32, 128, 512, 4, 3, 1), (32, 128, 256, 4, 2, 1)])

    seen = set()
    for bm, bn, bk, warps, stages, requested in candidates:
        if bn > max_bn or bk > max_bk:
            continue
        while stages > 1 and _mx_decode_smem(nargs, bm, bn, bk, stages) > smem_limit:
            stages -= 1

        # Compare split and unsplit execution on the same tile. Avoid atomics
        # when the output grid already provides at least one CTA per SM.
        blocks = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        if requested == 1 or blocks >= sm_count:
            splits = (1,)
        elif bm == 32 and bn >= 64 and bk >= 256:
            # Reuse the same tile for the split comparison on long K tiles.
            splits = (1, 2, requested)
        else:
            splits = (requested,)
        for parts in splits:
            key = (bm, bn, bk, warps, stages, parts)
            if key in seen or parts > triton.cdiv(k, bk):
                continue
            seen.add(key)
            params = dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                          GROUP_SIZE_M=8, A_load_order=0, NUM_STAGES=stages)
            if split_k:
                params['SPLIT_K'] = parts
            else:
                # Match split-K's cache hints for repeated activations and streamed weights.
                params.update(a_evict='evict_last', b_evict='evict_first',
                              meta_evict_policy='evict_first')
            yield triton.Config(params, num_warps=warps, num_stages=stages,
                                pre_hook=init_to_zero('c_ptr') if parts > 1 else None)


def gpu_supports_bfloat16_atomicadd():
    #Triton tl.atomic_add doens't support bfloat16 on older GPUs.
    return (GPU_COMPUTE_CAPABILITY >= 9) and GEMLITE_USE_NATIVE_ATOMIC_BFP16

def splitk_output_dtype(input_dtype, output_dtype, elements_per_sample):
    # Repeated BF16 atomic adds lose precision for packed weight-only projections.
    if output_dtype == DType.BF16.value:
        if not gpu_supports_bfloat16_atomicadd() or (input_dtype == DType.BF16.value and elements_per_sample > 1):
            return torch.float32
    return DTYPE_TO_TORCH[output_dtype]


NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
def get_num_SMs(device):
    #return torch.cuda.get_device_properties(device).multi_processor_count
    return NUM_SMS #cache it to avoid driver ping - should be ok as multi-gpu systems tend to have the same devices

#Only powers of 2
def generate_autotune_lookup_v1(max_m=16384):
    return [min(2 ** int(math.ceil(math.log2(M))), max_m) if (M > 0) else 0 for M in range(max_m + 1)]

#Powers of 2 but also (power of 2 + next power of 2) / divisor, 
def generate_autotune_lookup_v2(max_m=16384, min_split=32, divisors=[2, 4], mode='next', include_vllm_config=False):
    lookup = [0] * (max_m + 1)
    autotune_vals = set()

    i = 0
    while (val := 2 ** i) <= max_m:
        autotune_vals.add(val)
        next_val = 2 ** (i + 1)
        if val >= min_split and next_val <= max_m:
            for d in divisors:
                interpolated = (val + next_val) // d
                autotune_vals.add(interpolated)
        i += 1

    if(include_vllm_config):
        autotune_vals.update([1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 
                             72, 80, 88, 96, 104, 112, 120, 128, 
                             136, 144, 152, 160, 168, 176, 184, 192,
                             200, 208, 216, 224, 232, 240, 248, 256, 384, 512])
    
    sorted_vals = sorted(autotune_vals)

    for m in range(max_m + 1):
        if(mode == 'next'):
            lookup[m] = min((x for x in sorted_vals if x >= m), default=None) #Next-value
        elif(mode == 'closest'):
            lookup[m] = min(sorted_vals, key=lambda x: (abs(x - m), x < m)) #Closest-Value
        else:
            raise Exception('Invalid mode.')
    return lookup

M_MAXVAL  = 4096 #1024, 4096, 16384
M_MAPPING = generate_autotune_lookup_v2(M_MAXVAL, mode='next')
def get_closest_m(M):
    return M_MAPPING[M] if M <= M_MAXVAL else M_MAXVAL
    
def get_gpu_shared_memory(device=0):
    return driver.active.utils.get_device_properties(device).get("max_shared_mem", 0)

###################################################################################
#Cached results to avoid runtime driver calls
IS_HIP = is_hip()