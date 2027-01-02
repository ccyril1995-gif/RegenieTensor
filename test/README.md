# Tests and benchmarks

From the repository root, activate the project environment and install the checkout with `python -m pip install -e .`. For native tests, follow the [CUDA build guide](../docs/NATIVE.md).

```bash
python -m unittest discover -s test -t . -v
python -m unittest test.test_native_corrections -v
```

Hardware-dependent tests skip when the required devices or extension are unavailable. [simulate.py](simulate.py) generates small input fixtures. Run `python test/simulate.py --help` for options.

## Benchmarks

The benchmarks run separately from unit tests. See the [100K reproduction commands](../README.md#reproduce-the-comparison) and [recorded results](benchmarks/benchmark-100k.json).

| Script | Purpose |
|---|---|
| [phase4_bench.py](benchmarks/phase4_bench.py) | Generate a synthetic cohort and time the upstream and native workflows |
| [phase4_compare.py](benchmarks/phase4_compare.py) | Match alleles and samples and measure numerical agreement |
| [bench_native.py](benchmarks/bench_native.py) | Compare PyTorch and native GPU execution |
| [benchmark_bgen.py](benchmarks/benchmark_bgen.py) | Measure BGEN streaming |
