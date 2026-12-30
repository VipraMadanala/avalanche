# Reproducing the measurements

Use the [development environment](../README.md) from the source root. Examples below use PowerShell. The repository contains measured logs, figures and saved decisions. It omits the dataset, trained parameters and resume files.

## Local measurement conditions

| Property | Original MNIST training | Delivery checks |
|---|---|---|
| Computer | Intel Core i7-13620H, 16 logical processors, 16,824,262,656 bytes OS-visible RAM (15.67 GiB) | Local Windows CIM identified LENOVO 83K1, IdeaPad Slim 3 15IRH10, 10 physical cores, 16 logical |
| OS | Python platform string `Windows-10-10.0.26300-SP0` | CIM reported Windows 11 Home Single Language, build 26300 |
| Python and packages | Python 3.11.9, NumPy 2.4.6, scipy-openblas 0.3.31.188.0, Matplotlib 3.11.2 | Same numerical stack, pytest 9.2.0, torch 2.16.0+cpu for gradients |
| Parallelism | CPU, 16 OpenBLAS threads, OpenMP and MKL variables set to 16 | Same for synthetic profiling, separate single-thread determinism tests |
| Power | AC, Best performance overlay on Balanced, battery 99–100%, no active charging at recorded boundaries | AC and Best performance verified before timing. Synthetic profile started at 71%, charging |
| Workload | Seeds 0, 1, 2, float32, batches of 128 with a final 88, evaluation batches of 1,000 | Synthetic profile seed 0, float32, fixed batch of 128. Demo seed 0, one batch of 20 validation images |
| Peak process memory | 550.33, 550.36, 550.25 MiB for seeds 0–2 including data verification | 63,070,208 bytes for the profile. Demo child peak unknown |

The machine family, physical cores and OS edition were queried at packaging time. [Hardware record](../results/delivery/hardware.json) · [Training metadata](../results/mlp_mnist/seed0/meta.json) · [Run summary](../results/mlp_mnist/summary.json) · [Profile](../results/delivery/profile.json) · [Demo](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/delivery/verification.json). Background load and thermal state are unknown. These are local Windows measurements. Hosted CI has separate [configuration](../.github/workflows/ci.yml).

## Offline inspection

These commands need installed dependencies and the source archive only. They do not train the MNIST model. The agreement command checks the saved decision records and runs the gradient reference tests. Its input is the archived three-seed evidence. The output goes to a different directory.

```powershell
python -m pip check
python -m pytest -q --strict-markers -rs
python -m pytest -q --strict-markers -rs -m torch_ref
python -m experiments.demo
python -m experiments.delivery_checks --output-root runs/checks
python -m experiments.stability_demo --output-root runs/checks
```

The offline demo works without training files. It prints derivatives and replays 20 saved decisions, reconstructing labels from the saved mistake list. With matching local seed-0 weights and data it also classifies 20 validation examples using the [training transform](../results/delivery/seed0.json). These examples illustrate inference only.

To redraw curves offline from the archived measurements, use a new plot-only directory. Copy just the CSV and final records. This works without checkpoints or model weights. Never reuse this directory for training.

```powershell
$plots = "runs/figures"
python -m experiments.records --output-root $plots
if ($LASTEXITCODE) { throw "Evidence export failed" }
foreach ($kind in "mnist","ablations","overfit") {
    python -m experiments.plot_curves --kind $kind --output-root $plots
    if ($LASTEXITCODE) { throw "Plotting failed for $kind" }
}
```

## Reproduce the CPU comparison

Use the [development setup](../README.md) and a verified local cache. Each script requires a new directory. These examples select four numerical threads for the recorded workload. The PowerShell variable applies only to this terminal and its child processes. On Linux, prefix each Python command with `AVALANCHE_THREADS=4`.

```powershell
$env:AVALANCHE_THREADS = "4"
python -m experiments.compare_pytorch --output runs/reference/validation
python -m experiments.compare_steps --output runs/reference/steps
```

The [validation reference](../experiments/compare_pytorch.py) verifies the seed-12345 split digest, cache hash and training-only normalization against the original metadata. The mean and population SD on the unit scale are 0.13076552548 and 0.30822519720. Its loader decodes training archive members only. It transposes the three freshly initialized weight matrices, copies biases, uses the original shuffler and generates both dropout masks from separate Avalanche NumPy streams with keep probability 0.8.

Before training it compares all 128×10 logits with a fresh Avalanche forward pass for each seed. The archive stores only the first logit row, its label and batch statistics. The first row and the loss are checked against those saved values too. Float32 matrix products can differ near zero, so the logit check uses rtol 1e−5 and atol 2e−5. The scalar mean loss uses rtol and atol 1e−6. The largest observed full-batch discrepancy was [3.07e−6](../results/benchmarks/validation/initial.json). State is rebuilt after these checks.

The reference reads the exact rates from the original CSV files. Adam uses betas (0.9, 0.999), epsilon 1e−8 and zero decay. Each epoch uses 429 batches of 128 and one of 88. Metrics weight individual examples. Epoch timing includes validation in batches of 1,000 and excludes writing the CSV. Final shuffle and both dropout stream hashes matched the local Avalanche checkpoints for every seed. The [reference summary](../results/benchmarks/validation/summary.json) includes these digests, wall times, power readings and process peak memory.

The [step benchmark](../experiments/compare_steps.py) uses fresh processes with alternating order. Each trial reuses a seeded random batch, identical starting weights and the same Adam settings with a constant 0.001 rate. Both implementations generate NumPy dropout masks inside the timed step. The collector checks input, initialization and final random-state hashes, initial loss and valid sample counts. Missing or unequal runtime thread readings suppress the ratio. The OpenBLAS query uses the Windows NumPy wheel's exported symbol. Other builds may report unknown.

| Trial | Raw times including runtime metadata |
|---|---|
| 0 | [Avalanche](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/benchmarks/steps/avalanche0.json) · [PyTorch](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/benchmarks/steps/torch0.json) |
| 1 | [PyTorch](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/benchmarks/steps/torch1.json) · [Avalanche](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/benchmarks/steps/avalanche1.json) |
| 2 | [Avalanche](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/benchmarks/steps/avalanche2.json) · [PyTorch](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/benchmarks/steps/torch2.json) |

Both comparisons ran locally on the same Lenovo laptop with CPU PyTorch 2.16.0+cpu, NumPy 2.4.6, Python 3.11.9 and four active numerical threads. The validation process took 66.93 seconds including model setup and checks, excluding plot generation. Its peak working set was 750,899,200 bytes. The readings showed AC, Best performance and no active charging. The [reference measurements](../results/benchmarks/validation/summary.json) and [trial records](../results/benchmarks/steps/summary.json) were collected on a locally modified tree based on `dc9bb3e`.

## Thread controls and optional historical timing

Ordinary training, ablations and profiling leave native settings alone unless `AVALANCHE_THREADS` is supplied before startup. Unavailable readings are recorded as JSON null. Portable runs do not require a particular laptop, power mode, thread count or operating system.

To request the original conditions, set `AVALANCHE_THREADS=16` and add `--strict-timing` to training, ablations or the synthetic profile. This requires AC, the Windows Best performance overlay and 16 verified OpenBLAS threads. The [original sweep](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/thread_sweep/summary.json) and [repeat](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/thread_sweep_best_performance/summary.json) selected 16 threads for their measured matrix dimensions. These experiments are separate from the four-thread comparison.

```powershell
$env:AVALANCHE_THREADS = "16"
python -m experiments.thread_sweep --output runs/measure/thread_sweep
python -m experiments.benchmark.microbench --output runs/measure/layout
python -m experiments.delivery_checks --profile --strict-timing --output-root runs/measure
```

Use a fresh terminal to return to native thread settings.

## New MNIST experiments

Use these commands **only for an independent new series**. Inspecting existing results requires no training. Each main run scores the test split once after epoch 20. Never start a new series to retry scoring or tune on test outcomes.

Choose a new writable parent outside `results/` and keep it fixed. The default is `runs/local`. The shared input cache stays in `data/`. MNIST is the default. The compatible `--mnist-only` option selects the same route. The mutually exclusive `--all-datasets` flag explicitly enables the older multi-cache workflow. The default path verifies the raw IDX checksums and needs network access only for missing source files. It checks the seed-12345 permutation and normalization from the training subset.

```powershell
$run = "runs/trial"
python -m experiments.prepare_data --output-root $run
python -m experiments.prepare_data --mnist-only --verify-only --output-root $run
python -m experiments.overfit --output "$run/overfit"
python -m experiments.plot_curves --kind overfit --output-root $run
```

Run the three main seeds and a separate validation-only repeat. Output directories are `mlp_mnist/seed0`, `mlp_mnist/seed1`, `mlp_mnist/seed2` and `mlp_mnist/repeat0` under the chosen parent.

```powershell
foreach ($seed in 0,1,2) {
    python -m experiments.train_mlp_mnist --seed $seed --output-root $run
    if ($LASTEXITCODE) { throw "Inspect seed $seed before continuing" }
}
python -m experiments.train_mlp_mnist --seed 0 --repeat-validation --output-root $run
python -m experiments.plot_curves --kind mnist --output-root $run
python -m experiments.error_analysis --output-root $run
```

Error analysis uses saved decisions and corrections. It reads pixels for the mistake galleries only. Each ten-epoch comparison writes to `ablations/<name>` and stops at validation. After all 15 runs, the verifier needs the locally generated weights, checkpoints and final scoring guards.

```powershell
foreach ($name in "baseline","sgd","nesterov","adamw","xavier","normal","zeros","dropout0","dropout5","lr_low","lr_high") {
    python -m experiments.ablations $name --output-root $run
    if ($LASTEXITCODE) { throw "Inspect $name before continuing" }
}
python -m experiments.plot_curves --kind ablations --output-root $run
python -m experiments.stability_demo --output-root $run
python -m experiments.verify_mnist --output-root $run
```

### Resume the same run

Use the original command with `--resume` after interruption, preserving the seed, mode and parent. Examples for the first seed and the baseline comparison follow.

```powershell
python -m experiments.train_mlp_mnist --seed 0 --output-root $run --resume
python -m experiments.ablations baseline --output-root $run --resume
```

A completed `final.json` makes resume a no-op. The normal start refuses an existing run. An absent run cannot resume. An exclusive `test.started` guard without a completed result requires manual investigation. Preserve that guard. The archive has no resume state. [Synthetic routing tests](../tests/test_release_paths.py) exercise this workflow without loading any official examples.

## Original evidence

The [original snapshot](https://github.com/VipraMadanala/avalanche/tree/b6594f1464ad69083d89ccd5845d6c99a588622a) contains all 178 original files under results and benchmarks. Individual historical links target that revision. The local suite uses the [training records](../results/records/training.json), [thread sweeps](../results/records/threads.json) and [paired trials](../results/benchmarks/steps/trials.json) without a download. Each entry preserves the exact UTF-8 text and its SHA-256. The reader checks the group digests, schema and allowed paths before restoring records.

The optional preservation bundle is separate from this checkout. If supplied, compare SHA-256 before extraction into an empty directory. Reject duplicate, unsafe or unexpected paths and check each member against the manifest, whose file entries contain byte length and SHA-256.

| File | SHA-256 |
|---|---|
| avalanche-evidence-b6594f1.zip | `6f705193d2b76b717007ebdfda251f2ce089a297a19018ec38342b70ffc7f31e` |
| avalanche-evidence-b6594f1.manifest.json | `48db3b899c77afcf0346503de7711b38b95204e4732eb0cf61bdf120312ab86e` |

The export command restores the logs and final records for plotting. The plotter produces fresh per-run subdirectories. The published comparison index collects individual charts under curves/ and links the original CSVs. Keep generated output separate. The full training verifier additionally needs local weights and checkpoints.
