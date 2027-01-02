"""Build a separate optional binary against the active environment's PyTorch."""
import sys
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="regenie-tensor-cuda",
    version="0.6.0",
    python_requires=">=3.10",
    packages=[],
    ext_modules=[CUDAExtension(
        "_regenie_cuda", ["bindings.cpp", "kernels.cu"],
        extra_compile_args={"cxx": (["/O2", "/std:c++17"] if sys.platform=="win32" else ["-O2", "-g0"]), "nvcc": ["-O3", "-lineinfo"]},
    )],
    cmdclass={"build_ext": BuildExtension},
)
