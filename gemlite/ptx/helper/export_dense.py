# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Offline NVFP4 exporter. Keep Triton's exact winner separate from driver PTX."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
from triton.backends.nvidia import compiler as nvidia
from triton.compiler import ASTSource

import gemlite
from gemlite import core
from gemlite.helper import A4W4_NVFP_dynamic


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_assembly(kernel):
    """Replay Triton's actual assembler stage, including when tuning hit its cache."""
    md = kernel.metadata
    backend = nvidia.CUDABackend(md.target)
    tool = Path(nvidia.get_ptxas(md.target.arch).path)
    options = backend.parse_options(md._asdict())
    # Only observe the backend module in this single-threaded offline exporter.
    # Let Triton build the full command so flags and overrides stay in sync.
    commands = []

    def observe(argv, *args, **kwargs):
        if Path(argv[0]).samefile(tool):
            commands.append(list(argv))
        return subprocess.run(argv, *args, **kwargs)

    process = SimpleNamespace(**vars(subprocess))
    process.run = observe
    with patch.object(nvidia, "subprocess", process):
        rebuilt = backend.make_cubin(kernel.asm["ptx"], md._asdict(), options, md.target.arch)

    if len(commands) != 1 or commands[0][-2] != "-o" or not commands[0][-3].endswith(".ptx"):
        raise RuntimeError("Cannot identify Triton's ptxas invocation. Check the installed Triton backend.")
    if rebuilt != kernel.asm["cubin"]:
        raise RuntimeError(
            f"Triton CUBIN mismatch: cached {digest(kernel.asm['cubin'])}, "
            f"reassembled {digest(rebuilt)}. Check the cache and compiler before exporting."
        )
    return {
        "path": str(tool.resolve()),
        "version": subprocess.check_output([tool, "--version"], text=True).strip(),
        "sha256": digest(tool.read_bytes()),
        "flags": commands[0][1:-3],
        "verified_byte_identical": True,
    }


def contract(kernel):
    md = kernel.metadata
    if (
        md.name != "gemm_MX_kernel"
        or md.num_ctas != 1
        or md.global_scratch_size
        or md.profile_scratch_size
        or md.launch_pdl
        or md.launch_cooperative_grid
    ):
        raise ValueError("Expected plain gemm_MX_kernel without scratch or cooperative launch")
    ptx = kernel.asm["ptx"]
    if "kind::mxf4nvf4" not in ptx or ".target sm_120a" not in ptx:
        raise ValueError("Expected native SM120a NVFP4 PTX")
    signature = kernel.src.signature
    params = [[name, dtype] for name, dtype in signature.items() if dtype != "constexpr"]
    params.extend([["global_scratch", "*u8"], ["profile_scratch", "*u8"]])
    widths = [64 if t.startswith("*") else {"i32": 32, "u1": 8}[t] for _, t in params]
    declared = re.findall(r"\.param\s+\.u(\d+)", ptx.split(".reqntid")[0])
    if widths != list(map(int, declared)):
        raise ValueError("The Triton signature and PTX argument widths disagree")
    names = list(signature)
    constants = {
        names[i]: v if isinstance(v, (bool, str, int, float)) else str(v)
        for (i,), v in kernel.src.constants.items()
    }
    if not all(constants["EVEN_" + axis] for axis in "MNK"):
        raise ValueError("This exporter requires full tiles on M, N and K")
    return dict(
        entry=md.name,
        target="sm_120a",
        ptx_isa=re.search(r"\.version (\d+\.\d+)", ptx).group(1),
        constexpr=constants,
        launch=dict(
            threads=md.num_warps * md.warp_size, shared_bytes=md.shared, grid="(M/BM)*(N/BN)", params=params
        ),
    )


def save_reference(folder, stock, tuning, device):
    # No comments or other edits to the baseline. Put all metadata in a sidecar.
    ptx = stock.asm["ptx"].encode()
    cubin = stock.asm["cubin"]
    abi = contract(stock)
    tools = verify_assembly(stock)
    info = dict(
        schema=1,
        **abi,
        autotune=tuning,
        tuned_on=device,
        assembler=tools,
        ptx_sha256=digest(ptx),
        cubin_sha256=digest(cubin),
        registers=stock.n_regs,
        spills=stock.n_spills,
        triton_cache_key=stock.metadata.hash,
        triton=triton.__version__,
        triton_backend_sha256=digest(Path(nvidia.__file__).read_bytes()),
        gemlite=gemlite.__version__,
        torch=str(torch.__version__),
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(gemlite.__file__).resolve().parent, text=True
        ).strip(),
    )
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "original.ptx").write_bytes(ptx)
    (folder / "original.cubin").write_bytes(cubin)
    (folder / "reference.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Verified Triton baseline", folder, info["cubin_sha256"])
    return info


def write_variant(folder, kernel, kind, reference):
    abi = contract(kernel)
    _, k, n = reference["autotune"]["reference_mkn"]
    cfg = reference["autotune"]["config"]
    tile = [cfg["BLOCK_SIZE_" + axis] for axis in "MNK"]
    version = {"control": 1, "aligned": 2}[kind]
    ident = "gemm_" + "x".join(map(str, tile)) + f"_v{version}"
    body = kernel.asm["ptx"].encode()
    meta = dict(
        schema=1,
        id=ident,
        **abi,
        body_sha256=digest(body),
        operation="dense_nvfp4_bf16",
        layout="gemlite_2d_e4m3_g16",
        accumulation="fp32",
        constraints=dict(
            mnk_multiple=tile,
            pointer_alignment=16,
            index_bits=32,
            fixed_nk=[n, k] if kind == "control" else None,
        ),
        autotune=reference["autotune"],
        tuned_on=reference["tuned_on"],
        optimized_for=None,
        origin=dict(
            variant=kind,
            gemlite=reference["gemlite"],
            triton=reference["triton"],
            torch=reference["torch"],
            commit=reference["commit"],
            triton_cache_key=kernel.metadata.hash,
            original_sha256=reference["ptx_sha256"],
            original_cubin_sha256=reference["cubin_sha256"],
        ),
    )
    path = folder / (ident + ".ptx")
    with path.open("xb") as f:
        f.write(
            b"// gemlite_ptx "
            + json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
            + b"\n"
            + body
        )
    print("Exported", path)


def export(root, m, k, n, driver_ptx_version=None):
    gpu = torch.cuda.get_device_properties(0)
    if (gpu.major, gpu.minor) != (12, 0) or core.get_matmul_type(m, 4, True, 16, 2) != "GEMM":
        raise ValueError("Expected an SM120 dense prefill GEMM")
    if min(m, k, n) <= 0 or k % 256 or max(m * n, m * k, k * n) >= 2**31:
        raise ValueError("Expected positive 32-bit dimensions and 16-aligned scale strides")
    folder = Path(root) / f"sm_{gpu.major}{gpu.minor}a" / "a4w4_dense_nvfp4" / "references" / f"{m}x{k}x{n}"
    if folder.exists():
        raise FileExistsError("A reference for this workload exists. Use a fresh export directory.")
    import pynvml as nv

    nv.nvmlInit()
    try:
        device = dict(
            gpu=gpu.name, driver=nv.nvmlSystemGetDriverVersion(), path="Triton stock specialization + ptxas"
        )
    finally:
        nv.nvmlShutdown()

    gemlite.set_backend("triton")
    gemlite.enable_cudagraph_autotune(True)
    gemlite.reset_config()
    op = core.GEMLITE_TRITON_MAPPING["GEMM"].kernel[1]
    op.cache_results = False
    tune = op.run

    def record(*args, **kwargs):
        stock = tune(*args, **kwargs)
        cfg = op.best_config.all_kwargs()
        tuning = dict(
            config=cfg,
            mode="fast",
            cuda_graph=True,
            trials=len(op.configs_timings),
            reference_mkn=[m, k, n],
            key=dict(zip(op.keys, next(iter(op.cache)))),
        )
        reference = save_reference(folder, stock, tuning, device)
        if driver_ptx_version is None:
            return stock

        control = op.fn.run(*args, **kwargs, **cfg, ptx_version=driver_ptx_version)
        write_variant(folder, control, "control", reference)
        # Make N, K and their dependent strides runtime arguments in the
        # reusable variant only. The JIT loader checks the alignment contract.
        src = control.src
        sig, const, attrs = dict(src.signature), dict(src.constants), dict(src.attrs)
        for field in ("N", "K", "stride_am", "stride_bn", "stride_cm", "stride_meta_a_m", "stride_meta_g"):
            pos = (list(sig).index(field),)
            if sig[field] != "constexpr" or const.pop(pos) % 16:
                raise ValueError(f"Expected a 16-aligned specialization for {field}")
            sig[field] = "i32"
            attrs[pos] = [["tt.divisibility", 16]]
        dynamic = ASTSource(src.fn, sig, const, attrs)
        compiled = triton.compile(
            dynamic,
            target=control.metadata.target,
            options=dict(
                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"], ptx_version=driver_ptx_version
            ),
        )
        write_variant(folder, compiled, "aligned", reference)
        return stock

    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()), patch.object(op, "run", record):
        torch.manual_seed(0)
        layer = A4W4_NVFP_dynamic(dtype=torch.bfloat16).from_linear(
            torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
        )
        layer(torch.randn((m, k), device="cuda", dtype=torch.bfloat16))
        torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("m", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("n", type=int)
    parser.add_argument(
        "--driver-ptx-version",
        type=int,
        help="Also export fixed and reusable driver candidates, e.g. 90 for PTX ISA 9.0",
    )
    args = parser.parse_args()
    export(args.output, args.m, args.k, args.n, args.driver_ptx_version)
