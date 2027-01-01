# RegenieTensor 0.4

Experimental PyTorch implementation of two-step whole-genome regression for quantitative and binary traits. This is an independent research prototype based on the [REGENIE method](https://rgcgithub.github.io/regenie/overview/). It is unaffiliated with the upstream authors.

- Shared blockwise ridge fits for multiple traits, cross-validated level-one models and chromosome-specific LOCO predictions.
- CUDA decoding of packed BED genotypes, batched Firth likelihood-ratio tests, and two-sided saddlepoint approximation (SPA).
- Trait parallelism across visible NVIDIA devices, plus a CPU implementation.
- Memory-mapped BGEN blocks with bounded prefetch, parallel decoding and pinned CUDA transfers.

[Linux deployment](LINUX.md) · [Python wheel](regenie_tensor_prototype-0.4.0-py3-none-any.whl) · [Original REGENIE](https://github.com/rgcgithub/regenie)

## Quick start

Clone the repository and enter the project directory.

```bash
git clone https://github.com/ccyril1995-gif/RegenieTensor.git
cd RegenieTensor
```

With Python 3.12, venv support and an NVIDIA driver compatible with the selected PyTorch build, run these commands from the source directory.

```bash
bash install-linux.sh
source .venv-linux/bin/activate
regenie-tensor --help
regenie-tensor --demo --device cuda --method regenie-qt --out demo.npz
```

To install the packaged release in an existing CUDA-enabled PyTorch environment, run `python -m pip install ./regenie_tensor_prototype-0.4.0-py3-none-any.whl`.

For a source install in a dedicated environment that already has PyTorch, run `python -m pip install .` and `python -m unittest discover -v`. Use --device cpu for CPU execution. Install a CUDA build of PyTorch to run on a GPU.

## Performance and agreement with REGENIE

On **100,000 synthetic samples × 100,000 variants**, RegenieTensor 0.4 completed the four two-trait analyses **3.90× to 6.96× faster** than [REGENIE 4.1.3](https://github.com/rgcgithub/regenie/releases/tag/v4.1.3). Both programs agreed on every significance call at **p ≤ 5 × 10⁻⁸**.

| Analysis (two traits per run) | REGENIE CPU | RegenieTensor GPU | Speedup | Largest absolute difference in −log₁₀(p) |
|---|---:|---:|---:|---:|
| Quantitative | 213.25 s | 30.63 s | 6.96× | 0.000489 |
| Binary score | 253.39 s | 48.51 s | 5.22× | 0.000458 |
| Binary + SPA | 253.39 s | 46.80 s | 5.41× | 0.000174 |
| Binary + Firth | 257.61 s | 66.09 s | 3.90× | 0.000450 |

**Timing.** Each row is one end-to-end observation on Ubuntu under WSL2 with a Ryzen 9 7900 (12 CPU threads) and a single RTX 4090 (PyTorch 2.11.0+cu128, FP64). REGENIE used the Linux MKL build. Both workflows read the same PLINK BED files. REGENIE ran two commands and wrote intermediate LOCO predictions. Each binary row includes the same 237.72 s Step 1 fit plus its own Step 2 time. Each GPU row includes a fresh Python process, CUDA startup, both steps and NPZ output. The GPU retained LOCO predictions in memory. Input generation and comparison were excluded. These single-run ratios do not measure multi-GPU scaling or establish a performance ranking between the binary corrections.

**Numerical agreement.** We aligned variants by ID, position, chromosome and alleles, and LOCO predictions by sample ID. All eight trait-by-analysis comparisons matched on lead variant and selected ridge parameter. The 800,000 comparisons include repeated analyses of the same two binary traits. The largest absolute differences were 5.16 × 10⁻⁷ for beta, 5.08 × 10⁻⁸ for SE and 0.000489 for −log₁₀(p). At a score threshold of 0.001, each program selected the same 302 trait–variant pairs for each correction (188 for B1 and 114 for B2). No corrections failed. Agreement with printed reference values includes rounding and does not establish calibration in real cohorts.

### Reproduce the comparison

Use a fresh directory name, a local copy of the official executable and an installed CUDA environment. The generator uses seed 202701, four autosomes, two covariates, five contiguous folds and blocks of 625 markers. The binary traits have 18,799 and 3,497 cases. The BED file alone takes 2.5 GB.

```bash
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
python phase4_bench.py cohort --generate --reference /path/to/regenie
python phase4_bench.py cohort
python phase4_compare.py cohort
```

See [per-trait errors, timings and commands](benchmark-100k.json). Executable paths are shortened for portability.

## File guide

| Task | Files |
|---|---|
| Install or run the CLI | [Linux setup](LINUX.md), [installer](install-linux.sh), [command-line options](regenie_tensor.py) |
| Read genotypes and match samples | [BED, BGEN and PGEN readers](genotypes.py) |
| Fit and test traits | [Ridge and association engine](rt_engine.py), [CPU corrections](rt_corrections.py), [CUDA corrections](rt_gpu.py) |
| Stream BGEN or distribute traits | [Prefetch and GPU scheduling](rt_parallel.py), [I/O timing](benchmark_bgen.py) |
| Generate and verify synthetic data | [Small fixtures](simulate.py), [100k workload](phase4_bench.py), [reference comparison](phase4_compare.py) |
| Check correctness | [File formats](test_files.py), [regression](test_tensor.py), [binary models](test_phase3.py), [GPU dispatch](test_phase4.py) |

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

