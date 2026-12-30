# Avalanche on MNIST

## 1. What was built

Avalanche implements first-order reverse-mode differentiation, dense layers, fused cross-entropy and optimizers in NumPy. The [classifier](../experiments/train_mlp_mnist.py) flattens each image and applies 784→512→256→10 affine transforms. He-normal hidden layers use ReLU and 0.2 inverted dropout. The output uses Xavier uniform weights. Biases start at zero.

The [training record](../results/mlp_mnist/seed0/meta.json) fixes 55,000 training and 5,000 validation examples with split seed 12345. Only training pixels determine normalization. Float32 Adam starts at 0.001 without decay. Cosine annealing advances once per epoch for 20 epochs. Sample-weighted metrics include the last 88 examples after 429 full batches of 128. Evaluation disables dropout and graph recording, using batches of 1,000. Each seed scored the 10,000 test images once at the final epoch.

## 2. Results

| Seed | Initial loss | Validation | Test | Errors | Median epoch | Step |
|---|---:|---:|---:|---:|---:|---:|
| [0](../results/mlp_mnist/seed0/final.json) | 3.68259 | 98.62% | 98.59% | 141 | 8.68 s | 20.34 ms |
| [1](../results/mlp_mnist/seed1/final.json) | 3.10116 | 98.64% | 98.62% | 138 | 8.45 s | 19.33 ms |
| [2](../results/mlp_mnist/seed2/final.json) | 3.20844 | 98.70% | 98.58% | 142 | 8.24 s | 19.22 ms |

[Mean test accuracy](../results/mlp_mnist/summary.json) was **98.5967%** with **0.0170 percentage points population SD**. All seeds exceeded 97%. This measures training variation on one fixed test set.

![Training and validation across the three seeds](../results/mlp_mnist/curves.png)

**Why the first losses exceeded ln(10).** Equal logits give loss $\ln 10$. For row-centered logits $c$, loss is $\ln 10+\log(\mathrm{mean}_j\,e^{c_j})-c_y$. The first extra term is nonnegative by convexity. The [seed 0](../results/mlp_mnist/seed0/initial.json), [seed 1](../results/mlp_mnist/seed1/initial.json) and [seed 2](../results/mlp_mnist/seed2/initial.json) batches had mean spread terms of 1.264, 1.034 and 1.038 against mean centered target scores of −0.116, 0.235 and 0.132. The random networks already assigned uneven probabilities. All three spreads outweighed the target score.

**Shared errors.** Reconstruct labels from saved decisions and true labels at mistaken indices. Cross-check labels across seeds and require exact agreement with each mistake list. Of [197 distinct missed images](../results/delivery/agreement.json), 66 were missed by one seed, 38 by two and 93 by all three. This counts shared indices regardless of the wrong class. The leading confusion was [4 versus 9](../results/mlp_mnist/seed0/confusion.png) for every seed.

**Eleven validation-only runs.** The [ten-epoch comparisons](../results/ablations/summary.md) used seed 0 and a shared 98.38% baseline. Nesterov reached 98.44%, AdamW 98.40% and SGD 97.66% at their specified rates. Dropout 0 and 0.5 reached 98.44% and 97.70%. Adam at 0.0001 and 0.01 reached 96.80% and 97.50%. These are single-seed recipe comparisons.

Xavier hidden weights reached 98.62% and a normal initialization with SD 0.01 reached 98.54%. [Zero hidden weights](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/zeros/initial.json) produced zero features and zero ReLU slopes. Only the output bias learned, giving a constant prediction of 1 and 11.96% validation accuracy.

## 3. Agreement with PyTorch

### Gradient accuracy

[Maximum absolute discrepancies](../results/delivery/agreement.json) compare gradients for matched parameters and inputs. Forward differences are excluded.

| Precision | Operations | Layers and loss | Whole network |
|---|---:|---:|---:|
| float32 | 9.537e−7 | 1.192e−7 | 2.533e−7 |
| float64 | 1.776e−15 | 2.220e−16 | 3.678e−16 |

### Validation accuracy

The [PyTorch reference](../experiments/compare_pytorch.py) trained on the original training partition. It used the same shuffled batches, initial parameters, inverted dropout streams and logged learning rates. The original Avalanche validation logs supply the comparison. Only the PyTorch reference was trained for this comparison. Neither the reference nor its input checks read test examples.

| Seed | Avalanche at epoch 20 | PyTorch at epoch 20 | Avalanche minus PyTorch (percentage points) |
|---|---:|---:|---:|
| [0](../results/benchmarks/validation/seed0.csv) | 98.62% | 98.70% | −0.08 |
| [1](../results/benchmarks/validation/seed1.csv) | 98.64% | 98.72% | −0.08 |
| [2](../results/benchmarks/validation/seed2.csv) | 98.70% | 98.82% | −0.12 |
| [Mean](../results/benchmarks/validation/summary.json) | 98.6533% | 98.7467% | −0.0933 |

![CPU reference training and validation curves](../results/benchmarks/validation/curves.png)

The three gaps correspond to four, four and six validation images. The archived runs used 16 numerical threads and the reference used four. This single split and small seed count limit generalization. Different numerical kernels can accumulate rounding differences over thousands of updates.

### CPU step times

The [paired trials](../results/benchmarks/steps/summary.json) used four verified numerical threads per framework. Each fresh process used the same synthetic float32 batch of 128 within a pair. Timing includes clearing gradients, forward and backward computation, generating both dropout masks and updating parameters. It excludes setup, input preparation, metrics and logging.

| Trial | First process | Avalanche median (ms) | PyTorch median (ms) | Time ratio |
|---|---|---:|---:|---:|
| 0 | Avalanche | 9.590 | 1.687 | 5.69× |
| 1 | PyTorch | 9.491 | 1.732 | 5.48× |
| 2 | Avalanche | 9.173 | 1.762 | 5.21× |

The median of the three Avalanche/PyTorch ratios was **5.48×**. Each median uses 50 steps after five warm-ups. These numbers apply to this CPU workload. They cannot predict end-to-end training time or isolate the causes of the difference.

The [original Windows training times](REPRODUCE.md) in section 2 use the median of 20 epoch medians after discarding five steps per epoch. Epoch times include validation and exclude checkpoint writes. In a [separate 16-thread Avalanche profile](../results/delivery/profile.json), matrix products occupied 35.74% of measured step time. This divides the total time in 450 products by elapsed time over 50 synthetic steps.

## 4. Verification highlights

[725 tests at the earlier verification revision](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/delivery/verification.json) passed with zero skips. Float64 central differences, 343 PyTorch gradient cases and independent NumPy optimizer trajectories check different failure modes. A validation-only repeat reproduced all six seed-0 parameter arrays byte for byte. [Verification details](VERIFICATION.md)

## 5. Problems found and lessons

A broadcast bias needs contributions summed over every replicated axis. Shared variables need contributions from every edge. Mutable aliases can corrupt saved values, so the engine protects public storage and detects stale versions. Updating a public snapshot would leave the next forward pass unchanged. Optimizers use checked leaf assignment and tests evaluate the updated model.

Finite differences lose small perturbations beside large offsets. Well-scaled checks and independent references complement each other. For [extreme logits](../results/mlp_mnist/stability.json), naive cross-entropy returned infinity. Shifting before exponentiation and subtracting the target logit directly gave a finite loss of 2000 and gradient `[1, 0, -1]`.

## Curve index

[Three main runs](../results/mlp_mnist/curves.png) · [Validation repeat](../results/mlp_mnist/repeat0/curves.png) · [Eleven individual comparisons](../results/ablations/summary.md) · [Three memorization runs](../results/overfit/curves.png) · [Three reference runs](../results/benchmarks/validation/curves.png).

For each seed, inspect the confusion matrix and examples in [seed 0](../results/mlp_mnist/seed0), [seed 1](../results/mlp_mnist/seed1) and [seed 2](../results/mlp_mnist/seed2).
