# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
import os
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import Extension, find_packages, setup
try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:
    try:
        from wheel.bdist_wheel import bdist_wheel
    except ImportError:
        bdist_wheel = None
from setuptools.command.build_ext import build_ext

_SUPPORTED_BACKENDS = ("triton", "ptx")


def _warn_ptx_skip(reason: str) -> None:
    print(
        f"\nWARNING: Could not build GemLite PTX backend ({reason}).\n"
        "Continuing installation with the Triton backend only.\n"
        "Set GEMLITE_BUILD_BACKENDS=triton to skip attempting the PTX build.\n",
        file=sys.stderr,
        flush=True,
    )


def _parse_build_backends() -> set[str]:
    raw = os.environ.get("GEMLITE_BUILD_BACKENDS")
    if raw is None or not raw.strip():
        return {"triton", "ptx"} if sys.platform == "linux" else {"triton"}
    backends = {token.strip().lower() for token in raw.split(",") if token.strip()}
    unknown = sorted(backends - set(_SUPPORTED_BACKENDS))
    if not backends or unknown:
        supported = ", ".join(_SUPPORTED_BACKENDS)
        raise ValueError(
            f"Invalid GEMLITE_BUILD_BACKENDS={raw!r}; supported backends are: {supported}."
        )
    return backends


def _should_build_ptx() -> bool:
    backends = _parse_build_backends()
    if "ptx" not in backends:
        return False
    if sys.platform != "linux":
        _warn_ptx_skip(f"PTX backend is only supported on Linux (detected {sys.platform})")
        return False
    return True


def _find_cuda_home(env: dict[str, str]) -> str:
    explicit = env.get("CUDA_HOME") or env.get("CUDA_PATH")
    if explicit:
        header = Path(explicit) / "include" / "cuda.h"
        if header.is_file():
            return explicit
        raise RuntimeError(f"CUDA headers not found at {header}")

    for pkg_name, subpath in (
        ("nvidia-cuda-runtime", "nvidia/cu13"),
        ("nvidia-cuda-runtime-cu13", "nvidia/cu13"),
        ("nvidia-cuda-runtime-cu12", "nvidia/cuda_runtime"),
    ):
        try:
            candidate = Path(distribution(pkg_name).locate_file(subpath))
        except PackageNotFoundError:
            continue
        if (candidate / "include" / "cuda.h").is_file():
            return str(candidate)

    if Path("/usr/local/cuda/include/cuda.h").is_file():
        return "/usr/local/cuda"
    if Path("/usr/include/cuda.h").is_file():
        return ""
    raise RuntimeError(
        "CUDA headers (cuda.h) not found; set CUDA_HOME or install nvidia-cuda-runtime"
    )


class BuildPTX(build_ext):
    """Use the standalone Makefile for wheel and editable builds (fail-soft)."""

    def get_ext_filename(self, fullname):
        return os.path.join(*fullname.split(".")) + ".so"

    def get_outputs(self):
        return [path for path in super().get_outputs() if os.path.exists(path)]

    def get_output_mapping(self):
        return {
            regular: inplace
            for regular, inplace in super().get_output_mapping().items()
            if os.path.exists(regular) and os.path.exists(inplace)
        }

    def build_extension(self, ext):
        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        try:
            if shutil.which("make") is None:
                raise RuntimeError("'make' was not found in PATH")
            env = os.environ.copy()
            cuda_home = _find_cuda_home(env)
            if cuda_home:
                env["CUDA_HOME"] = cuda_home
            else:
                env.pop("CUDA_HOME", None)
            output.parent.mkdir(parents=True, exist_ok=True)
            cmd = ["make", "-C", "gemlite/ptx", "all", f"LIB={output}"]
            if self.force:
                cmd.insert(1, "-B")
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                last_lines = " | ".join(
                    line.strip() for line in detail.splitlines()[-3:] if line.strip()
                )
                raise RuntimeError(last_lines or f"make exited with status {result.returncode}")
            if not output.is_file():
                raise RuntimeError(f"make did not produce {output}")
        except Exception as exc:
            output.unlink(missing_ok=True)
            _warn_ptx_skip(str(exc))


cmdclass = {"build_ext": BuildPTX}
if bdist_wheel is not None:
    class DriverWheel(bdist_wheel):
        def run(self):
            if not self.skip_build:
                build_ext_cmd = self.reinitialize_command("build_ext")
                build_ext_cmd.inplace = False
                self.run_command("build")
                self.skip_build = True
            build_ext_cmd = self.get_finalized_command("build_ext")
            if not build_ext_cmd.get_outputs():
                self.root_is_pure = True
            super().run()

        def get_tag(self):
            if self.root_is_pure:
                return "py3", "none", "any"
            # ctypes loads a C ABI library with no CPython or PyTorch symbols.
            return "py3", "none", super().get_tag()[2]

    cmdclass["bdist_wheel"] = DriverWheel


ext_modules = (
    [Extension("gemlite.ptx.libgemlite_ptx", ["gemlite/ptx/gemlite_ptx.cpp"], optional=True)]
    if _should_build_ptx()
    else []
)

setup(
    name='gemlite',
    version="0.7.0",
    url="https://github.com/mobiusml/gemlite/",
    author="Dr. Hicham Badri",
    author_email="hicham@mobiuslabs.com",
    license="Apache 2",
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    packages=find_packages(include=["gemlite", "gemlite.*"]),
    package_data={
        "gemlite": ["configs/*.json"],
        "gemlite.ptx": [
            "Makefile", "exports.map", "*.cpp", "*.h", "formats/*.h", "README.md",
            "kernels/*/manifest.json", "kernels/*/README.md", "kernels/*/*/README.md",
            "kernels/*/*/manifest.json", "kernels/*/*/*.ptx",
        ],
        "gemlite.ptx.helper": ["*.cpp", "shapes.json"],
    },
    include_package_data=False,
    install_requires=["numpy", "tqdm", "triton>=3.6.0"],
    entry_points={
        "vllm.general_plugins": [
            "gemlite = gemlite.vllm.backend:register",
        ],
    },
)
