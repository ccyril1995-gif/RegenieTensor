# RegenieTensor 0.6.0

Experimental PyTorch implementation with optional C++17/CUDA acceleration of two-step whole-genome regression for quantitative and binary traits. This is an independent research prototype based on the [REGENIE method](https://rgcgithub.github.io/regenie/overview/). It is unaffiliated with the upstream authors.

- Shared blockwise ridge fits for multiple traits, cross-validated level-one models and chromosome-specific LOCO predictions.
- CUDA decoding of packed BED genotypes, batched Firth likelihood-ratio tests, and two-sided saddlepoint approximation (SPA).
- Trait parallelism across visible NVIDIA devices, plus a CPU implementation.
- Memory-mapped BGEN blocks with bounded prefetch, parallel decoding and pinned CUDA transfers.

[Linux deployment](docs/LINUX.md) · [Native installation and benchmarks](docs/NATIVE.md) · [Original REGENIE](https://github.com/rgcgithub/regenie)

See the [100K accuracy and speed comparison](#comparison-with-regenie-413).

## Quick start

Clone this repository or extract the 0.6.0 archive and enter its top-level source directory. With Python 3.12, venv support and an NVIDIA driver compatible with the selected PyTorch build, run these commands from the source directory.

```bash
bash bin/install-linux.sh
source .venv-linux/bin/activate
regenie-tensor --help
regenie-tensor --demo --device cuda --method regenie-qt --out demo.npz
```

The commands above install the base package. For **native Firth and SPA**, install the [matching wheels](docs/NATIVE.md#install-the-packaged-wheels) or run `bash bin/build-native.sh` with a matching CUDA toolkit and C++17 compiler. Verify with `regenie-tensor --demo --device cuda --method regenie-qt --backend native --out native.npz`.

For a source install in a dedicated environment that already has PyTorch, run `python -m pip install .` and `python -m unittest discover -s test -t . -v`. Use --device cpu for CPU execution. Install a CUDA build of PyTorch to run on a GPU.

## C++/CUDA backend

Version 0.6 runs the constrained and full Firth fits and both SPA tails in C++ with FP64 CUDA kernels and ATen. Python selects marker batches and collects results. [Correction tests](test/test_native_corrections.py) check separation, extreme tails and sparse variants.

Follow the [installation guide](docs/NATIVE.md) to add the compiled extension. Choose `--backend native --device cuda` to require it, or `--backend torch` to run the PyTorch implementation. The two-stage engine defaults to `auto`. Check the `backend` field in each NPZ output.

- [C++ bindings and model operations](native/bindings.cpp) and [CUDA kernels](native/kernels.cu) implement the accelerated path.
- [Python loader](src/rt_native.py), [tests](test/test_native.py) and [comparison script](test/benchmarks/bench_native.py) support deployment and validation.

## Comparison with REGENIE 4.1.3

Each run used **100,000 synthetic samples × 100,000 variants** and two traits. The last two columns compare −log₁₀(p) against the printed [REGENIE 4.1.3](https://github.com/rgcgithub/regenie/releases/tag/v4.1.3) results across 200,000 tests per row and within the subset receiving corrections.

| Analysis | REGENIE | Native 0.6 | Speedup | Max absolute error | Max on corrected tests |
|---|---:|---:|---:|---:|---:|
| Quantitative | 213.25 s | 25.16 s | 8.47× | 0.000489 | — |
| Binary score | 258.74 s | 42.90 s | 6.03× | 0.000458 | — |
| Binary + SPA | 259.08 s | 43.85 s | 5.91× | 0.000174 | 0.000174 |
| Binary + Firth | 262.78 s | 62.45 s | 4.21× | 0.00045 | 0.00045 |

**Agreement.** All lead variants, ridge choices and significance calls at p ≤ 5 × 10⁻⁸ matched. At a score p-value threshold of 0.001, both implementations selected the same **302 trait–variant pairs** for each correction (188 for B1 and 114 for B2). All corrected tests produced finite results. Across the four rows the largest absolute differences were 5.15e-07 for beta, 5.01e-07 for standard error and 0.000489 for −log₁₀(p). These comparisons include rounding in the reference output. The binary rows reuse the same two traits.

**Native port check.** Compared with the archived RegenieTensor 0.4 PyTorch results on the same cohort, the maximum absolute change in −log₁₀(p) among corrected pairs was 2.13 × 10⁻¹⁴ for SPA and 6.79 × 10⁻¹² for Firth.

**Timing.** Single end-to-end runs on Ubuntu under WSL2, Ryzen 9 7900 (12 threads for REGENIE MKL) and one RTX 4090 (PyTorch 2.11.0+cu128, FP64). Each native run started a new Python process, read PLINK BED, ran both stages and wrote NPZ output. REGENIE wrote LOCO files between stages. Each binary reference time includes the shared 243.02 s Step 1 fit and its own Step 2. The binary reference was rerun and the quantitative reference came from the previous run on the same files. Build and test work overlapped part of the binary reference fit. The earlier binary fit took 237.72 s. The ratios measure full workflows, including I/O and startup, and cannot isolate correction kernel speed.

### Reproduce the comparison

Use a fresh directory name, the official executable and both 0.6 wheels installed in a CUDA environment. The benchmark requires native dispatch. The generator uses seed 202701, four autosomes, two covariates, five contiguous folds and blocks of 625 markers. The binary traits have 18,799 and 3,497 cases. The BED file alone takes 2.5 GB.

```bash
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
python test/benchmarks/phase4_bench.py cohort --generate --reference /path/to/regenie
python test/benchmarks/phase4_bench.py cohort
python test/benchmarks/phase4_compare.py cohort
```

See [per-trait errors, timings and commands](test/benchmarks/benchmark-100k.json). Executable paths are shortened for portability.

## Repository layout

| Directory | Contents |
|---|---|
| [bin/](bin/) | CLI launcher, Linux installer and CUDA build script |
| [src/](src/) | Python modules and command-line interface |
| [native/](native/) | C++ bindings, CUDA kernels and extension build files |
| [test/](test/) | Unit tests, synthetic fixtures and [benchmarks](test/benchmarks/) |
| [docs/](docs/) | Linux and CUDA setup guides |
| [wheels/](wheels/) | Prebuilt distributions and SHA-256 checksums |

From a checkout with dependencies installed, run `./bin/regenie-tensor --help` on Linux. After installation, use `regenie-tensor` on either platform. Run the [test suite](test/README.md) from the repository root.

### File guide

| Task | Files |
|---|---|
| Install or run the CLI | [Linux setup](docs/LINUX.md), [installer](bin/install-linux.sh), [command-line options](src/regenie_tensor.py) |
| Read genotypes and match samples | [BED, BGEN and PGEN readers](src/genotypes.py) |
| Fit and test traits | [Ridge and association engine](src/rt_engine.py), [CPU corrections](src/rt_corrections.py), [PyTorch corrections](src/rt_gpu.py), [C++ corrections](native/corrections.h), [CUDA terms](native/corrections.cuh) |
| Stream BGEN or distribute traits | [Prefetch and GPU scheduling](src/rt_parallel.py), [I/O timing](test/benchmarks/benchmark_bgen.py) |
| Generate and verify synthetic data | [Small fixtures](test/simulate.py), [100k workload](test/benchmarks/phase4_bench.py), [reference comparison](test/benchmarks/phase4_compare.py) |
| Check correctness | [File formats](test/test_files.py), [regression](test/test_tensor.py), [binary models](test/test_phase3.py), [GPU dispatch](test/test_phase4.py) |

## Example analyses

```bash
common=(--bed sim --phenoFile pheno --covarFile cov --device cuda --block 625 --folds 5)
regenie-tensor "${common[@]}" --qt --phenoColList Q1,Q2 --out quantitative.npz
regenie-tensor "${common[@]}" --bt --phenoColList B1,B2 --out score.npz
regenie-tensor "${common[@]}" --bt --phenoColList B1,B2 --firth --pThresh .001 --out firth.npz
regenie-tensor "${common[@]}" --bt --phenoColList B1,B2 --spa --pThresh .001 --out spa.npz

# Fit from BED and test separate imputed markers from BGEN.
regenie-tensor "${common[@]}" --qt --phenoCol Q1 --test-bgen imputed.bgen \
  --test-sample imputed.sample --io-workers 4 --out imputed.npz

# Two visible GPUs and at least two named traits are required for this example.
regenie-tensor "${common[@]}" --gpus 0,1 --bt --phenoColList B1,B2 --firth --out two-gpu.npz
```

Each command performs both steps. Use a new output filename per run. The CLI preserves existing files. Use separate jobs for quantitative and binary phenotypes.

## Input contract

* --bed takes a PLINK 1 prefix with SNP-major BED, BIM and FAM. --bgen takes a full BGEN path. The first listed allele is the counted effect allele unless --ref-first is set. For the separate test file use --test-ref-first.
* BGEN supports unphased diploid biallelic layout 2 with 8- or 16-bit probabilities, raw, zlib or Zstandard. Supply a standard Oxford --sample file with ID_1 and ID_2. Embedded IDs must match IID or FID_IID in order. With embedded IDs alone the entire embedded string is used for both FID and IID.
* --pgen takes a prefix with PGEN, PVAR and PSAM and requires PLINK 2 on PATH or via --plink2. This uses temporary 16-bit BGEN conversion and counts ALT. Allow disk space and possible quantization.
* Use unique named markers sorted by physical position within autosomes 1–22 and at least two training chromosomes. Separate Step 2 inputs must have identical sample IDs and order, and chromosomes represented in Step 1. In the absence of --test-bgen the same markers are used twice.
* Phenotype and covariate tables use whitespace with FID IID headers. Rows are matched by both identifiers. Provide all samples exactly once. Use --phenoCol for a single phenotype or --phenoColList for a comma-separated list. All remaining covariate columns are numerical. Omit the intercept.
* Use complete observations and code binary traits as 0 or 1. Remove missing-value sentinels such as -9. Each training split needs both outcome classes. Genotype missingness is mean-imputed. Apply sample and marker QC, MAC and INFO filtering externally.
* Legacy --data takes a folder containing g.npy, chrom.npy, y.npy and optional cov.npy in consistent order. The legacy --demo and --data modes use one quantitative trait. File modes use the current engine unless --method prototype is selected.

## Models and outputs

The default engine uses contiguous folds, covariate projection, standardized level-zero predictions and an h² grid of 0.01, 0.25, 0.5, 0.75 and 0.99. Step 2 tests account for leave-one-chromosome-out offsets. Logistic score tests may be corrected below --pThresh (default 0.05). Choose one of --firth or --spa. Firth uses a constrained penalized null and full likelihood-ratio test with information-based SE. SPA uses a normal approximation to the noncarrier contribution at 50% or more zero doses. Add --spa-full for the full Bernoulli calculation. SPA effects are signed normal-equivalent scores times SE.

```python
import numpy as np
with np.load("firth.npz") as r:
    for i, trait in enumerate(r["traits"]):
        print(trait, np.unique(r["test"][i], return_counts=True))
        if np.isfinite(r["neg_log10_p"][i]).any():
            j = np.nanargmax(r["neg_log10_p"][i])
            print(r["variant"][j], r["allele1"][j], r["beta"][i,j],
                  r["se"][i,j], r["neg_log10_p"][i,j])
```

With --phenoColList the leading axis is trait order. beta, se, p, neg_log10_p and test have shape traits × markers. LOCO has shape traits × chromosome × sample. --phenoCol squeezes the trait axis. File outputs include sample and marker metadata. The test field identifies qt, score, firth, spa, failed or invalid. Failed corrections return NaN. Check these counts and use neg_log10_p for extreme tails. cv_loss is mean squared error or mean negative log likelihood, and penalty records selected h².

## Limits

This package covers additive single-variant tests. Missing-phenotype handling, genotype filtering, convergence rules and sparse calculations may differ from upstream. Validate with reference results and null simulations for the intended cohort. No gene tests, survival models or distributed multi-node execution are included. The multi-GPU path is experimental. Single-GPU testing used an RTX 4090 on Windows and Ubuntu under WSL2. The physical two-GPU test remains unverified.

Method reference — Mbatchou et al., [Computationally efficient whole-genome regression for quantitative and binary traits](https://doi.org/10.1038/s41588-021-00870-7), Nature Genetics 53, 1097–1103 (2021).
