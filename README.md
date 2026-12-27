# Avalanche

Train dense neural networks on CPU with **NumPy as the only runtime dependency**. Avalanche builds a graph as you compute, then follows it backwards to calculate gradients. Its handwritten digit classifier averaged **98.5967% test accuracy** on MNIST across three seeds.

- `Tensor` supports broadcasting, batched matrix multiplication, reductions and indexed operations.
- Combine linear layers, activations and dropout in a `Sequential` model.
- Train with stable cross-entropy, SGD, Adam or AdamW. Use step or cosine learning rates.

[Design](docs/DESIGN.md) · [Verification](docs/VERIFICATION.md) · [Results and comparison](docs/WRITEUP.md) · [Reproduce the runs](docs/REPRODUCE.md)

## Install from source

Use Python 3.11 or newer. Open a terminal in the source directory. The commands below create a fresh environment and install the package.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Train, save and reload a classifier

This example learns to distinguish points inside a circle from points outside it. The last 128 rows stay out of training. You can run it from any writable directory with the installed package. It writes `classifier.npz`.

```python
import numpy as np
from avalanche import Tensor, backend, nn, no_grad, optim
from avalanche.data.dataloader import DataLoader
from avalanche.utils.serialization import load, save

backend.seed(7)
rng = np.random.default_rng(7)
x = rng.uniform(-1, 1, (640, 2)).astype(np.float32)
y = (np.sum(x**2, axis=1) < 0.6).astype(np.int64)
train = DataLoader(x[:512], y[:512], batch_size=32, shuffle=True)

def classifier():
    return nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))

model = classifier()
optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()
model.train()
for epoch in range(30):
    for features, labels in train:
        optimizer.zero_grad()
        logits = model(Tensor(features))
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

def predict(net, features):
    net.eval()
    with no_grad():
        return net(Tensor(features)).numpy().argmax(axis=1)

predictions = predict(model, x[512:])
save("classifier.npz", model.state_dict())
restored = classifier()
restored.load_state_dict(load("classifier.npz"))
reloaded = predict(restored, x[512:])
np.testing.assert_array_equal(predictions, reloaded)
print(f"Held-out accuracy {np.mean(reloaded == y[512:]):.2%}")
print("First five predictions", reloaded[:5])
```

Gradients accumulate. `zero_grad()` clears the previous batch. Feed raw class scores (logits) into cross-entropy, which computes log probabilities stably. `loss.backward()` calculates gradients and `step()` updates the parameters. `eval()` disables training behavior such as dropout. `no_grad()` saves memory by turning off graph recording.

### Use your own data

Supply float32 features of shape `(N, D)` and an integer label vector of shape `(N,)`. Map the C classes to integers from 0 through C−1. Split the rows before fitting any preprocessing. Use only training rows to calculate means and scales, then apply those same values to other rows. Keep the class mapping and preprocessing with your model.

Replace `2` in the first layer with D and the final output width with C. A batch of B examples produces `(B, C)` logits. Change the hidden width in both adjacent layers together. Recreate the same architecture when loading parameters.

| Task | Syntax |
|---|---|
| Track an input | `x = Tensor(values, requires_grad=True)` |
| Differentiate a scalar | `loss.backward()` then inspect `x.grad` |
| Inspect the graph | `loss.to_dot()` returns DOT text |
| Keep an intermediate gradient | `x.retain_grad()` before backward |
| Copy values outside the graph | `x.numpy()` for an array or `x.detach()` for a tensor |
| Switch modes | `model.train()` and `model.eval()` |
| Store parameters | `save(path, model.state_dict())` |
| Restore parameters | `model.load_state_dict(load(path))` |

## MNIST results

The [training script](experiments/train_mlp_mnist.py) uses a 784 → 512 → 256 → 10 network with ReLU and 20% dropout after each hidden layer. Each run used the same 55,000 training and 5,000 validation examples. The final model was scored once on 10,000 test images after 20 epochs.

| Seed | Validation | Test | Median epoch |
|---|---:|---:|---:|
| [0](results/mlp_mnist/seed0/log.csv) | 98.62% | 98.59% | 8.68 s |
| [1](results/mlp_mnist/seed1/log.csv) | 98.64% | 98.62% | 8.45 s |
| [2](results/mlp_mnist/seed2/log.csv) | 98.70% | 98.58% | 8.24 s |

[Mean test accuracy](results/mlp_mnist/summary.json) was **98.5967%**, with a population standard deviation of **0.0170 percentage points** across seeds. Epoch timings include validation on the original 16-thread Windows setup.

![MNIST training and validation loss and accuracy by epoch](results/mlp_mnist/curves.png)

### CPU comparison

An independent PyTorch reference used the same initial parameters, batch order, dropout streams and logged learning rates. Mean **validation** accuracy was [98.6533% for Avalanche and 98.7467% for PyTorch](benchmarks/validation/summary.json). The reference used four threads. The archived Avalanche runs used 16. There is no PyTorch test score.

A separate [four-thread synthetic benchmark](benchmarks/steps/summary.json) measured training steps on the same laptop. The median of three paired Avalanche/PyTorch time ratios was **5.48×**. This measures one workload from gradient clearing through the optimizer update. Real training also involves data loading, evaluation and checkpointing.

## Optional development setup

Run these commands from the source root after activating the environment. The development extras supply pytest and Matplotlib. CPU PyTorch supports gradient checks and the separate reference experiments.

```text
python -m pip install ".[dev]"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip check
python -m pytest -q --strict-markers -rs
python -m pytest -q --strict-markers -rs -m torch_ref
python -m experiments.demo
```

The [gradient tests](docs/VERIFICATION.md) include 343 PyTorch reference cases. The offline demo prints a graph, checks a derivative and shows stable cross-entropy. It replays saved test decisions. Live validation requires local weights and the matching data cache.

## Practical limits

- The library supports dense CPU models and first-order derivatives. Matrix multiplication requires at least two dimensions on each side.
- A tied maximum sends its gradient to the first maximum in C order. ReLU uses slope zero at zero. Variance uses the population denominator.
- Python literals default to float32. Float32 and float64 arrays retain their precision. Mixed tensor arithmetic follows NumPy promotion. Non-tensor operands are converted to the tensor's dtype. Each leaf receives gradients in its own dtype.
- A loader tracks one active iterator. Breaking early leaves the cursor at the next batch. Save its state to resume with the same data and settings. A model state dictionary alone omits optimizer, scheduler and random state.
- Dataset files and weights stay local. [Reproduction instructions](docs/REPRODUCE.md) explain output directories, interruption recovery and optional strict timing.
