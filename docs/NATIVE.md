# RegenieTensor 0.6.0 on CUDA

The optional extension uses pybind11 to expose C++17 functions on PyTorch tensors. CUDA kernels decode packed PLINK BED calls, impute missing genotypes and reduce marker statistics in FP64. C++ coordinates projection, blockwise ridge solves, logistic regression and quantitative and binary score calculations through ATen. Each call uses the active CUDA stream and releases the Python GIL.

Python still coordinates folds, chromosome exclusion, level-one quantitative fitting, BGEN input and GPU scheduling. With the native backend, [C++](../native/corrections.h) controls Firth and SPA iteration, batched CUDA linear algebra and tail probabilities. [CUDA kernels](../native/corrections.cuh) fuse per-sample likelihood, probability and weight calculations for Firth and tilted score and curvature calculations for SPA. Firth uses the full Jeffreys determinant in the constrained and alternative fits. SPA supports dense and sparse two-sided tests. The convergence checks synchronize with the host. Select `--backend torch` for the original PyTorch implementation. This is an independent research implementation. The native extension depends on PyTorch.

[100K benchmark and accuracy](../README.md#comparison-with-regenie-413) · [Raw results](../test/benchmarks/benchmark-100k.json) · [Wheel checksums](../wheels/SHA256SUMS)

## Install the packaged wheels

Install the base wheel and exactly one platform extension below. Upgrade both packages together when moving from 0.5.

Use an activated virtual environment with PyTorch 2.11.0+cu128 and a compatible NVIDIA driver. Both extension wheels target SM 8.9 (tested on one RTX 4090). The Python ABI, platform and PyTorch build must match. The Linux build was tested under Ubuntu on WSL2. Rebuild for a different GPU architecture, toolchain or PyTorch ABI.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install wheels/regenie_tensor_prototype-0.6.0-py3-none-any.whl

```

Linux x86-64, CPython 3.12

```bash
python -m pip install wheels/regenie_tensor_cuda-0.6.0-cp312-cp312-linux_x86_64.whl

```

Windows x64, CPython 3.13

```powershell
python -m pip install wheels/regenie_tensor_cuda-0.6.0-cp313-cp313-win_amd64.whl
```

## Build for another GPU

Install the matching CUDA toolkit including nvcc, Python development headers and a compatible C++ compiler. Set CUDA_HOME to the toolkit directory and add its bin directory to PATH. On Linux with an active CUDA PyTorch environment, run the following from the source directory.

```bash
export TORCH_CUDA_ARCH_LIST="8.9"  # replace with the target compute capability
export MAX_JOBS=2
bash bin/build-native.sh
```

On Windows use an x64 Visual Studio developer shell with the virtual environment active. Set CUDA_PATH and CUDA_HOME to the toolkit root.

```powershell
$env:TORCH_CUDA_ARCH_LIST="8.9"
python -m pip install ninja setuptools wheel
python -m pip install .
python -m pip install --no-build-isolation --no-deps --force-reinstall ./native
```

## Verify and use

```bash
regenie-tensor --demo --method regenie-qt --device cuda --backend native --out demo-native.npz
python -m unittest discover -s test -t . -v
```

```python
import numpy as np
from rt_engine import analyze

rng = np.random.default_rng(37)
g = rng.binomial(2, 0.3, (512, 64)).astype(float)
chrom = np.repeat(np.arange(1, 5), 16)
y = rng.normal(size=(512, 2))
result = analyze(g, chrom, y, block=16, device="cuda", backend="native")
print(result["backend"], result["beta"].shape)
```

The two-stage engine uses `auto` by default. It selects PyTorch on CPU or when the extension is absent. An incompatible installed extension raises a load error. Rebuild it or specify `--backend torch`. Explicit `native` requires CUDA. The legacy prototype uses PyTorch. Use `--method regenie-qt` for two-stage array demos.


## Correction checks

Run `python -m unittest test.test_native_corrections -v` to compare with independent CPU fits and check dispatch, sparse variants, separated outcomes and failed fits. For a side-by-side comparison of both CUDA backends on the synthetic 100K cohort, run the following after generating it as described in the README.

```bash
python test/benchmarks/bench_native.py cohort --modes spa firth --runs 2 --out paired.json
```

This optional in-process timer excludes startup and file output. The published upstream comparison uses separate processes and includes those costs.
