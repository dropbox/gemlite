# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
import os
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
import subprocess
import sys

from setuptools import Extension, find_packages, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext


class BuildPTX(build_ext):
    """Use the standalone Makefile for wheel and editable builds."""

    def get_ext_filename(self, fullname):
        return os.path.join(*fullname.split(".")) + ".so"

    def build_extension(self, ext):
        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if not env.get("CUDA_HOME"):
            try:
                env["CUDA_HOME"] = str(distribution("nvidia-cuda-runtime").locate_file("nvidia/cu13"))
            except PackageNotFoundError:
                if Path("/usr/local/cuda/include/cuda.h").is_file():
                    env["CUDA_HOME"] = "/usr/local/cuda"
                else:
                    raise
        subprocess.run(["make", "-C", "gemlite/ptx", "all", f"LIB={output}"], env=env, check=True)


class DriverWheel(bdist_wheel):
    def get_tag(self):
        # ctypes loads a C ABI library with no CPython or PyTorch symbols.
        return "py3", "none", super().get_tag()[2]


setup(
    name='gemlite',
    version="0.7.0",
    url="https://github.com/mobiusml/gemlite/",
    author="Dr. Hicham Badri",
    author_email="hicham@mobiuslabs.com",
    license="Apache 2",
    ext_modules=[
        Extension("gemlite.ptx.libgemlite_ptx", ["gemlite/ptx/gemlite_ptx.cpp"])
    ] if sys.platform == "linux" else [],
    cmdclass={"build_ext": BuildPTX, "bdist_wheel": DriverWheel},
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
