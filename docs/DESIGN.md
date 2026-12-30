# Design

## A graph of local derivatives

[Tensor](../src/avalanche/tensor.py) holds an array, a gradient request flag and an optional operation context. [Function.apply](../src/avalanche/function.py) creates a context per call, keeps ordered parents and records their versions when gradients are enabled and any parent requests them. Forward maps raw arrays to one output. Each local backward maps an incoming array $G$ to a tuple of input-shaped contributions $J_i^\top G$. This contracts the Jacobian without allocating it.

For a scalar loss the seed is one. A non-scalar requires an exactly matching seed and differentiates its inner product with that seed. An explicit stack builds postorder, visiting each node once. Reverse traversal processes a node after all its consumers. A pass-local dictionary sums contributions along every edge, including repeated parents. Only requested leaf gradients persist by default. Call `retain_grad()` to inspect an intermediate. Separate backward calls add at the leaves. `zero_grad()` restores `None`, distinguishing unused parameters from zero gradients.

![Repeated variable and shared path](graph.png)

In [this graph](graph.dot), both input slots of the multiplication refer to the same tensor. Each contributes $x$ and addition contributes another unit, so the derivative of $\sum(x^2+x)$ is $2x+1$.

## Shapes and local derivatives

Broadcasting replicates values. Its transpose sums the copies. `unbroadcast(G, shape)` left-pads the input shape with ones, sums over expanded singleton dimensions with `keepdims=True`, then restores the exact input shape. For a bias of shape `(3,)` added to a `(2,3)` matrix, incoming rows `[1,2,3]` and `[4,5,6]` yield `[5,7,9]`. Apply this rule to both operands of binary operations.

In the table, products are elementwise unless written as `@`, $G$ is the output adjoint, $p$ is a probability vector and $n$ counts elements in a reduction group. Reductions first restore dropped axes and expand $G$.

| Forward | Backward and reason |
|---|---|
| $x+y$, $x-y$, $-x$ | Linearity gives $(G,G)$, $(G,-G)$ and $-G$. |
| $xy$, $x/y$ | The product rule gives $(Gy,Gx)$. Apply it to $xy^{-1}$ for $(G/y,-(G/y)(x/y))$. |
| $x^y$ | The power rule gives $Gyx^{y-1}$. Differentiating $\exp(y\log x)$ in $y$ gives $Gx^y\log x$ for positive bases. Constant integer powers also permit negative bases. |
| $\exp x$, $\log x$, $\sqrt{x}$, absolute value | Multiply $G$ by the output, $1/x$, $1/(2\sqrt{x})$ or the sign of $x$, respectively, where defined. The absolute-value convention at zero is zero. |
| Sum, mean | Every entry contributes with coefficient one or $1/n$. |
| Population variance | Differentiate $\mathrm{mean}(x^2)-\mathrm{mean}(x)^2$ to get $2G(x-\bar x)/n$. |
| Maximum | Route $G$ to the selected entry. Ties use the first maximum in original C order. |
| Reshape, flatten, transpose | Undo the rearrangement with the original shape or inverse axes. |
| Selection, concatenation | Scatter-add indexed contributions, including duplicate indices. Split concatenation at cumulative input lengths. |
| `A @ B` | From $dY=dA\,B+A\,dB$, contract with $G$ to obtain $GB^\top$ and $A^\top G$. Swap only the last two axes and sum shared batch dimensions. Both inputs have rank at least two. |
| ReLU, sigmoid, tanh | Multiply by the positive-input mask, $s(1-s)$ or $1-t^2$ from differentiating the activation. ReLU uses zero slope at zero. |
| Softmax, log-softmax | Normalization gives $\partial p_i/\partial x_j=p_i(\delta_{ij}-p_j)$. Contract to get $p(G-\sum Gp)$. For log probabilities the factor $p_i$ cancels, giving $G-p\sum G$. |

[Operation implementations](../src/avalanche/ops) · [Numerical cases and error bounds](VERIFICATION.md)

## Storage and recording

Construction copies caller data. Public `.data` is an immutable bytes-backed snapshot. `.numpy()` returns a writable copy and `detach()` makes an independent leaf. Internal raw access uses `_data` so kernels avoid copying each input. Views may share storage while recorded. Index arrays are copied and the loss saves the computed slope to isolate it from later label edits.

`assign(values)` requires a leaf inside `no_grad()`, checks shape, converts to its dtype, copies into existing storage and advances the version. Backward checks recorded versions before propagation and rejects stale graphs. Recompute the forward pass after updating a parameter. Nested `no_grad()` scopes restore the previous recording flag on exit. `eval()` switches layer behavior independently of recording.

## Classifier and numerical stability

An affine layer computes `X @ W + b` with weights `(in,out)`. He-normal hidden weights have variance $2/\mathrm{in}$. The output uses Xavier uniform bounds $\pm\sqrt{6/(\mathrm{in}+\mathrm{out})}$. Biases start at zero. Inverted dropout multiplies activations and their adjoints by the same sampled mask divided by the keep probability. Evaluation uses the identity.

Sigmoid uses $\exp(-|x|)$. Softmax and log-softmax shift by the group maximum. For [fused cross-entropy](../src/avalanche/nn/functional.py), set $s=z-\max z$ per row. Compute $\log\sum_j e^{s_j}-s_y$ and average over $N$ rows. Subtracting a constant cancels between terms and bounds every exponential by one. Differentiation gives $G(p-\mathrm{onehot}(y))/N$. Integer labels have no derivatives. The [extreme-logit case](../results/mlp_mnist/stability.json) remains finite even when a probability rounds to zero.

## Updates and scheduling

[Optimizers](../src/avalanche/optim) visit unique differentiable leaves under `no_grad()`, skip missing gradients and call `assign` once per used parameter. Slots follow parameter order.

- SGD uses $g=\nabla L+\lambda w$, $v_t=\mu v_{t-1}+g$ and $w\gets w-\eta v_t$ with zero initial velocity. Nesterov uses $g+\mu v_t$ as the update direction.
- Adam tracks $m_t=\beta_1 m_{t-1}+(1-\beta_1)g$ and $v_t=\beta_2 v_{t-1}+(1-\beta_2)g^2$. Divide by $1-\beta_1^t$ and $1-\beta_2^t$ to correct initialization bias. Subtract $\eta\hat m/(\sqrt{\hat v}+\epsilon)$ with a per-parameter step counter.
- AdamW uses the loss gradient alone for its moments and scales the old parameter by $1-\eta\lambda$ before subtracting the adaptive step.
- After $t$ epochs, StepLR gives $\eta_0\gamma^{\lfloor t/k\rfloor}$. Cosine annealing gives $\eta_{\min}+(\eta_0-\eta_{\min})(1+\cos(\pi t/T))/2$ over the scheduled horizon.

## Matrix layout

Use direct `a @ b` for matrix products. The sum of six pooled float32 medians was 2.494 ms direct versus 4.002 ms with contiguous copies at batch size 128 and 16 threads ([forward and backward measurements](../results/layout/summary.json)). This comparison applies to the measured layer shapes and BLAS implementation.

The [reproduction guide](REPRODUCE.md) describes how measured records remain separate from library imports.
