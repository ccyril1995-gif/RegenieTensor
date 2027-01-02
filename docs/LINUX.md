# Linux GPU deployment

Tested on Ubuntu under WSL2, Python 3.12.3, PyTorch 2.11.0+cu128, one RTX 4090. Bare-metal Linux and concurrent execution across physical GPUs remain unverified. Requirements include an NVIDIA driver compatible with the selected PyTorch runtime and Python venv support. The installer does not change the driver or system Python.

## Install

From a source checkout or extracted archive run the following commands.

```bash
nvidia-smi
bash bin/install-linux.sh
source .venv-linux/bin/activate
python -m pip check
regenie-tensor --help
```

Default installation creates .venv-linux in the checkout. RT_VENV may specify an existing dedicated virtual environment by absolute path. This option was used in WSL. On Ubuntu with missing ensurepip, install the matching python3-venv package. The installer downloads numerical packages and PyTorch CUDA dependencies. Set TORCH_VERSION and TORCH_INDEX together to select a compatible build from [PyTorch](https://pytorch.org/get-started/locally/). If a compatible CUDA environment is already configured, install with `python -m pip install .` or install the wheel directly.

After the base install, see [C++/CUDA setup](NATIVE.md) for prebuilt wheels and compilation on other GPUs.

## Check the installation

Run `python -m unittest discover -s test -t . -v` in the checkout. A single-GPU host skips the two-device test. Use `python -m unittest test.test_phase4.Phase4.test_dispatch -v` to check the dispatcher with simulated device assignments.

## Single-node scheduling

The --gpus argument accepts distinct visible ordinals. For example, with CUDA_VISIBLE_DEVICES=3,5 use --gpus 0,1. Select at least one same-type phenotype per GPU with --phenoColList. The scheduler assigns contiguous groups to separate worker threads. Each opens its own file reader, fits its traits on all samples and variants, and returns results in the original order. Sample, variant, chromosome and fold metadata are checked across workers. A single trait cannot be split across GPUs. Repeated reads and duplicate computation can outweigh parallelism for small trait counts.

Inside a two-GPU job allocation, first run `python -m unittest test.test_phase4.Phase4.test_two_devices -v`. A skip means the process sees fewer than two devices. Compare against a single-device job before scaling up.

```bash
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=12
regenie-tensor --bed sim --phenoFile pheno --covarFile cov --bt \
  --phenoColList B1,B2 --gpus 0,1 --device cuda --firth \
  --pThresh 0.001 --correction-batch 8 --block 625 --out two-gpu.npz
```

## Memory and I/O

* Model calculations use FP64. The reduced matrix alone requires about 8 × samples × traits per GPU × 5 × chromosome-specific blocks bytes. Batched ridge matrices, solver buffers, genotype blocks, logits, Hessians and LOCO add to this. Very small genotype blocks increase the number of level-one predictors.
* --correction-batch controls the maximum hit count per GPU correction batch within a block. Reduce it for many covariates or high memory use. Scores select candidates, and CUDA runs the iterative correction calculations on the selected device. The CPU still manages control flow, input decoding, final output and uncorrected probability conversion.
* --io-workers controls BGEN decoder threads per GPU. Zero uses synchronous decoding. Positive values enable a memory-mapped reader, independent decompression contexts, one pending host block and pinned nonblocking CUDA copies. Four is the default. Budget at least two FP64 blocks of host memory per reader. Use local scratch where possible. PGEN conversion requires additional disk per worker.
* The synthetic workload generator and comparison scripts are [phase4_bench.py](../test/benchmarks/phase4_bench.py) and [phase4_compare.py](../test/benchmarks/phase4_compare.py). The [README](../README.md) describes input and output formats.
