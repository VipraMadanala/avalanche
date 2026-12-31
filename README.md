

https://github.com/user-attachments/assets/f4267fc2-0c55-4d7e-8a68-a58d38defd5e



# Avalanche

Avalanche is a CPU neural network library built from scratch with **NumPy as its only runtime dependency**. It records the operations you run, computes gradients and updates model weights with SGD, Adam or AdamW. A dense classifier built with Avalanche averaged **98.5967% test accuracy** on MNIST across three seeds.

## Install

Use Python 3.11 or newer. In a Python environment of your choice, run

```sh
git clone https://github.com/VipraMadanala/avalanche.git
cd avalanche
python -m pip install .
```

## Train a classifier in one step

These two examples have two features each and belong to different classes. Starting a single linear layer at zero makes the first prediction a tie. Save the following as a Python file outside the package and run it with the same interpreter.

```python
import numpy as np
from avalanche import Tensor, nn, no_grad, optim

x = Tensor(np.array([[0., 1.], [1., 0.]], dtype=np.float32))
y = np.array([0, 1], dtype=np.int64)
model = nn.Sequential(nn.Linear(2, 2, init="zeros"))
opt = optim.SGD(model.parameters(), lr=0.1)
criterion = nn.CrossEntropyLoss()

model.train()
opt.zero_grad()
loss = criterion(model(x), y)
loss.backward()
opt.step()

with no_grad():
    scores = model.eval()(x)
    print(f"Loss {loss.item():.4f} -> {criterion(scores, y).item():.4f}")
    print("Predictions", scores.numpy().argmax(1).tolist())
```

Expected output

```text
Loss 0.6931 -> 0.6685
Predictions [0, 1]
```

Each operation remembers the inputs it needs. `loss.backward()` follows those connections in reverse, adding gradient contributions when a value was used more than once. `opt.step()` updates the weights. Start each new batch with `opt.zero_grad()` because gradients accumulate.

<details>
<summary>Train a larger model, save its weights and reload it</summary>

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


</details>

## Start here

- [Tensor](src/avalanche/tensor.py) and [Function](src/avalanche/function.py) record operations and walk the graph backwards.
- [Matrix multiplication](src/avalanche/ops/linalg.py) shows how one operation computes both input gradients.
- [Modules](src/avalanche/nn/module.py) own trainable parameters. [Functional operations](src/avalanche/nn/functional.py) implement dropout and stable cross-entropy.
- [Adam](src/avalanche/optim/adam.py) turns gradients into updates. [MNIST training](experiments/train_mlp_mnist.py) connects the layers, data and optimizer.
- [Operation tests](tests/test_autograd_ops.py) compare gradients with numerical estimates and PyTorch.

## Use your own data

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

An independent PyTorch reference used the same initial parameters, batch order, dropout streams and logged learning rates. Mean **validation** accuracy was [98.6533% for Avalanche and 98.7467% for PyTorch](results/benchmarks/validation/summary.json). The reference used four threads. The archived Avalanche runs used 16. There is no PyTorch test score.

A separate [four-thread synthetic benchmark](results/benchmarks/steps/summary.json) measured training steps on the same laptop. The median of three paired Avalanche/PyTorch time ratios was **5.48×**. This measures one workload from gradient clearing through the optimizer update. Real training also involves data loading, evaluation and checkpointing.

## Technical guides

[Design](docs/DESIGN.md) · [Verification](docs/VERIFICATION.md) · [Write-up and curves](docs/WRITEUP.md) · [Reproduction and original evidence](docs/REPRODUCE.md)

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

The [gradient tests](docs/VERIFICATION.md) include 343 PyTorch reference cases. The offline demo prints a graph, checks a derivative and shows stable cross-entropy. It replays saved test decisions. For live validation, supply a verified seed 0 bundle with `--assets PATH` or use local weights and the matching data cache.

## Practical limits

- The library supports dense CPU models and first-order derivatives. Matrix multiplication requires at least two dimensions on each side.
- A tied maximum sends its gradient to the first maximum in C order. ReLU uses slope zero at zero. Variance uses the population denominator.
- Python literals default to float32. Float32 and float64 arrays retain their precision. Mixed tensor arithmetic follows NumPy promotion. Non-tensor operands are converted to the tensor's dtype. Each leaf receives gradients in its own dtype.
- A loader tracks one active iterator. Breaking early leaves the cursor at the next batch. Save its state to resume with the same data and settings. A model state dictionary alone omits optimizer, scheduler and random state.
- Dataset files and weights stay local. [Reproduction instructions](docs/REPRODUCE.md) explain output directories, interruption recovery and optional strict timing.
