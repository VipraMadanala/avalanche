# Verification

[Local execution record](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/delivery/verification.json) · [Per-input discrepancies](../results/delivery/agreement.json) · [Environment and reproduction commands](REPRODUCE.md)

The historical Windows run at `cad9522` passed **725 tests with zero skips**, including **343 PyTorch gradient cases**. The reference count comprises 55 operation cases × three seeds × two dtypes, six layer and loss cases × two dtypes, and one whole-network test covering both dtypes. A separate reference-only run confirmed the count. The recorded demo and suite ran on the source revision in the log with new evidence files present. The CI workflow is a separate check.

## Three independent checks

**Finite differences.** [gradcheck](../src/avalanche/utils/gradcheck.py) scalarizes a vector output with one fixed random adjoint $R$, so $L(x)=\sum R f(x)$. For each floating input compare $v^\top J^\top R$ to $(L(x+hv)-L(x-hv))/(2h)$ with float64 and $h=10^{-6}$. Use every coordinate for up to 200 elements and five random unit directions for larger arrays. Each input must pass both relative L2 and maximum absolute bounds. The relative denominator is $\max(\|a\|_2+\|n\|_2,10^{-12})$ for analytic and numerical vectors.

Freeze random masks and labels, and avoid derivative discontinuities. Test tie and zero conventions directly. A large constant output offset can make both perturbed values round to the same float. Check an equivalent well-scaled expression and compare to independent derivatives. A directional sample can miss some errors.

**PyTorch autograd.** Use matched inputs, parameters, adjoints and masks. The acceptance rule is elementwise $|a-r|\leq\mathrm{atol}+\mathrm{rtol}|r|$. The numerical column lists relative / absolute limits. Reference columns list rtol / atol.

| Case | Numerical float64 | Reference float64 | Reference float32 |
|---|---:|---:|---:|
| Simple | 1e−7 / 1e−6 | 1e−7 / 1e−9 | 1e−4 / 1e−5 |
| Complex | 1e−6 / 1e−5 | 1e−6 / 1e−8 | 5e−4 / 5e−5 |

Layer and loss references use the simple reference bounds. Numerical fused loss and whole-network references use the complex bounds. The network runs in evaluation mode with gradient recording enabled on eight synthetic images. All six weight and bias arrays are compared, accounting for weight orientation.

| Maximum observed error | Numerical relative L2 | Numerical absolute | Reference absolute float64 | Reference absolute float32 |
|---|---:|---:|---:|---:|
| [Operation cases](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/c1/verification.json) | 1.069e−9 | 6.264e−9 | 1.776e−15 | 9.537e−7 |
| [Layers and loss](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/gradient_checks/p1.json) | 1.369e−10 | 3.096e−10 | 2.220e−16 | 1.192e−7 |
| [Whole network](../results/delivery/agreement.json) | — | — | 3.678e−16 | 2.533e−7 |

Numerical maxima come from the original coordinate and directional checks. The [reference collector](../experiments/delivery_checks.py) excludes the forward discrepancy from each operation record, checks coverage and saves absolute gradient errors by dtype, case and input. The whole-network record names each parameter. No whole-network numerical maximum was measured.

**Independent NumPy implementations.** [Reference formulas](../tests/reference) check updates and complete trajectories. The [optimizer checks](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/gradient_checks/verification.json) covered nine configurations over 50 steps. The largest absolute parameter difference was 3.33e−15 at rtol 1e−10 and atol 1e−12. Over 100 updates, the maximum loss gaps were 4.44e−16 for SGD and 2.22e−16 for Adam against limits of 1e−9 and 1e−8. Final float32 relative gaps were 1.83e−8 and 4.18e−8 against 1e−3.

## Regression and fault checks

- [Graph tests](../tests/test_autograd_engine.py) cover repeated edges, shared branches, multiple backward calls and long chains. [Update tests](../tests/test_updates.py) check the storage actually used in a new forward pass.
- [Twelve isolated mutations](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/gradient_checks/p1.json) each failed a targeted test after a passing control. Removing dropout scaling can still pass numerical differentiation because the incorrect forward and backward agree. The independent expectation and fixed-mask checks catch the scaling error. To replicate, use a disposable copy at the recorded revision, run the listed test, substitute its specified fragment once and rerun the same test.
- [Release tests](../tests/test_release_paths.py) train on synthetic inputs beside a mock archived final result. They interrupt, resume, count scoring accesses, skip a completed run, exercise a validation-only comparison and render plots. [Demo tests](../tests/test_demo.py) cover offline replay and package handling. [Evidence checks](../tests/test_mnist_evidence.py) use archived records.
- The [purity test](../tests/test_purity.py) checks dependency boundaries. Only the backend imports NumPy within the library. Reference and plotting packages stay outside it.

## Reproducibility

Named streams derive from a base seed and stable CRC32 name keys. The seed-12345 split fixes the first 55,000 shuffled training indices and the remaining 5,000 validation indices. Recompute the population mean and standard deviation on training pixels alone. Keep the 10,000 test examples separate until the fixed final epoch.

[Single-thread tests](../tests/test_mnist_training.py) compare fresh processes and restart from an epoch boundary. Parameters, Adam slots, scheduler, loader order, both dropout generators and numerical metrics must match. An atomic checkpoint is authoritative for restoring the CSV. The [validation-only seed-0 repeat](../results/mlp_mnist/summary.json) reproduced all six parameter arrays byte for byte and every epoch's non-timing metrics at 16 threads. This observation applies to the recorded stack. Other hardware, library versions and thread schedules can change rounding.

## Run the checks

```powershell
python -m pytest -q --strict-markers -rs
python -m pytest -q --strict-markers -rs -m torch_ref
python -m pytest -q -s tests/test_autograd_ops.py tests/test_layers.py tests/test_optimizers.py tests/test_trajectory.py
python -m pytest -q tests/test_release_paths.py tests/test_demo.py tests/test_mnist_training.py tests/test_delivery_checks.py
python -m experiments.delivery_checks --output-root runs/checks
```

The [reproduction guide](REPRODUCE.md) includes data checks, the 64-example [overfit curves](../results/overfit/curves.png), synthetic profiling, new training and resume.

## Evidence and provenance

- [Foundation controls](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/c0/review.json) include nine deliberately introduced errors covering repeated indices, random streams, numerical checks, cache validation and timing. The [autograd records](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/c1/verification.json) include the per-case results and negative controls. Per-seed numerical inputs are summarized in [seed 0](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/c1/seed0/checks.json), [seed 1](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/c1/seed1/checks.json) and [seed 2](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/c1/seed2/checks.json).
- Memorizing 64 synthetic examples exercises the complete update path. After 300 Adam updates, all three runs reached 100% training accuracy. Mean loss fell from [2.52718 to 0.001109](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/overfit/seed0/final.json), [2.63707 to 0.001112](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/overfit/seed1/final.json) and [2.97413 to 0.001468](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/overfit/seed2/final.json). This is a training check, separate from generalization.
- The MNIST run metadata for [seed 0](../results/mlp_mnist/seed0/meta.json) records a clean checkout at `add9340c`. [Seed 1](../results/mlp_mnist/seed1/meta.json) and [seed 2](../results/mlp_mnist/seed2/meta.json) recorded local changes at that revision. A dirty flag alone cannot identify the precise uncommitted contents. The [original training verification](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/mlp_mnist/verification.json) and the [later verification at cad9522](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/delivery/verification.json) predate the separate CPU comparisons.
- The 11 [validation-only comparisons](../results/ablations/summary.md) share one baseline. Their rates and schedules differ from the three main runs. The [high-rate run](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/lr_high/log.csv) recorded a 30.13-second final epoch. Its cause is unknown. The [confusion matrices](../results/mlp_mnist) and error galleries use stored class decisions and early mistakes in dataset order. The three most common pairs per seed can be inspected in [seed 0](../results/mlp_mnist/seed0/errors.json), [seed 1](../results/mlp_mnist/seed1/errors.json) and [seed 2](../results/mlp_mnist/seed2/errors.json).
- [Benchmark evidence tests](../tests/test_benchmark_evidence.py) compare all logged rates and counts, recompute validation gaps and reconstruct the three timing ratios from raw samples. [Pairing tests](../tests/test_pairing.py) reject mismatched inputs and check that unverified thread counts suppress speed claims. These checks do not require the dataset or rerun training.

## Evidence integrity

The session fixture reconstructs the original test inputs in a temporary directory using [the record reader](../experiments/records.py). The numerical assertions operate on individual measurements. The [migration checks](../tests/test_release_paths.py) cover missing, duplicated, unsafe and altered records, version checks, plot export and stray test artifacts. For the original development reports follow the commit-pinned links above.
