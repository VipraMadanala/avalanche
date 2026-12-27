"""Tensor storage and iterative reverse-mode differentiation."""

from avalanche import backend as be
from avalanche.function import is_grad_enabled, no_grad
# Delegate local derivatives to operations rather than embedding them in the traversal.
from avalanche.ops import activations, elementwise, linalg, reduce
from avalanche.ops import shape as shape_ops


class Tensor:
    """Floating array X of shape S. A backward seed G accumulates d(sum(X*G))/dX."""

    # Let reflected operators handle array constants on the left.
    __array_priority__ = 1000

    def __init__(self, data, requires_grad=False, dtype=None):
        """Own an independent leaf of shape S with an optional gradient of shape S."""
        # Python literals use the configured default. Typed arrays retain their precision.
        if dtype is None:
            source = getattr(data, "dtype", None)
            dtype = be.get_default_dtype()
            if source is not None and source in (be.np.float32, be.np.float64):
                dtype = source
        # Integer labels and indices belong outside the differentiable inputs.
        if be.np.dtype(dtype).type not in (be.np.float32, be.np.float64):
            raise TypeError("Tensor dtype must be float32 or float64")
        # Break external aliases so later host edits cannot corrupt saved values.
        self._data = be.asarray(data, dtype=dtype).copy()
        self.requires_grad = bool(requires_grad)
        # Leaves have neither a producer nor any accumulated contribution.
        self._ctx = self.grad = None
        self._version = 0
        self._retain = False

    @classmethod
    def _result(cls, value, ctx):
        out = cls.__new__(cls)
        # An untracked view must never give write access to another graph's inputs.
        out._data = value.copy() if ctx is None and value.base is not None else value
        out._version = 0
        out._retain = False
        # No incoming gradients exist until the first backward call.
        out.grad = None
        out._ctx = ctx
        # A graph exists exactly when the result is differentiable.
        out.requires_grad = ctx is not None
        return out

    def __len__(self):
        return len(self._data)

    def __repr__(self):
        return (f"Tensor(shape={self.shape}, dtype={self.dtype}, "
                f"requires_grad={self.requires_grad})")

    @property
    def data(self):
        """Read an immutable snapshot of shape S. Internal operations use _data."""
        # Even .base and setflags cannot grant writes to a bytes-backed snapshot.
        return be.np.frombuffer(self._data.tobytes(), dtype=self.dtype).reshape(self.shape)

    def assign(self, values):
        """Replace a leaf of shape S outside autograd, preserving dtype and storage."""
        if is_grad_enabled():
            raise RuntimeError("assign requires no_grad")
        if self._ctx is not None:
            raise RuntimeError("assign requires a leaf")
        values = be.asarray(values, dtype=self.dtype)
        if values.shape != self.shape:
            raise ValueError("Assignment shape mismatch")
        be.np.copyto(self._data, values)
        self._version += 1

    def retain_grad(self):
        """Keep this node's summed adjoint of shape S across backward calls."""
        if not self.requires_grad:
            raise ValueError("Tensor does not require gradients")
        self._retain = True

    @property
    def shape(self):
        """Return the dimensions S of X. Metadata has no derivative."""
        # Read dimensions without transferring array elements.
        return self._data.shape

    @property
    def ndim(self):
        """Return len(S), independent of the values in X."""
        # Rank determines the number of possible reduction axes.
        return self._data.ndim

    @property
    def size(self):
        """Return the product of S, independent of the values in X."""
        # Include the single element of a rank-zero array.
        return self._data.size

    @property
    def dtype(self):
        """Return the storage type shared by X and its gradient."""
        # Avoid changing precision when coercing scalar operands.
        return self._data.dtype

    def numpy(self):
        """Copy X to a host array of shape S outside the graph."""
        # A caller may safely modify the returned array.
        return be.to_numpy(self._data).copy()

    def item(self):
        """Extract one scalar for reporting, outside backward."""
        # Explicit scalar extraction is reserved for the caller's logging boundary.
        return self._data.item()

    def detach(self):
        """Return a leaf copy of X with shape S and no derivative link."""
        # Independent storage prevents writes through a detached alias.
        return Tensor(self._data, dtype=self.dtype)

    def zero_grad(self) -> None:
        """Clear the accumulated derivative of shape S before the next pass."""
        # A missing gradient also distinguishes unused leaves from true zeros.
        self.grad = None

    def _topology(self):
        # A second visit emits a node after its dependencies without recursion.
        stack = [(self, False)]
        seen, order = set(), []
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in seen:
                # Schedule each node once even when multiple edges reference it.
                seen.add(node)
                stack.append((node, True))
                if node._ctx is not None:
                    # Visit the original left argument first for deterministic order.
                    stack.extend((p, False) for p in reversed(node._ctx.parents))
        return order

    def backward(self, grad=None) -> None:
        """Accumulate d(sum(self*grad))/dX at each reachable X in its own shape.

        Only rank-zero outputs have an implicit unit seed. Each invocation
        propagates its own contributions, never gradients from a previous pass.
        """
        # A detached value has no requested derivative.
        if not self.requires_grad:
            raise ValueError("Tensor does not require gradients")
        if grad is None:
            # A vector output has many possible scalar objectives.
            if self.ndim:
                raise ValueError("A non-scalar output requires an explicit gradient")
            grad = be.xp.ones_like(self._data)
        # A Tensor seed specifies values only, without constructing a higher graph.
        seed = be.asarray(grad._data if isinstance(grad, Tensor) else grad, dtype=self.dtype)
        if seed.shape != self.shape:
            raise ValueError("Gradient shape must match the output shape")
        # Keep the pass-local adjoints separate from the persistent .grad buffers.
        # A caller may pass an existing .grad buffer as this invocation's seed.
        order = self._topology()
        # Validate every edge before touching gradients, including frozen factors.
        for node in order:
            ctx = node._ctx
            if ctx and any(p._version != v for p, v in zip(ctx.parents, ctx.versions)):
                raise RuntimeError("stale graph after assignment, repeat the forward pass")
        pending = {self: seed.copy()}
        for node in reversed(order):
            # Constants and nondifferentiable edges have no contributions.
            if node not in pending:
                continue
            g = pending.pop(node)
            # Copies avoid aliasing sibling gradients and read-only broadcast views.
            ctx = node._ctx
            if ctx is None or node._retain:
                if node.grad is None:
                    node.grad = g.copy()
                else:
                    node.grad += g
            if ctx is None:
                continue
            parts = ctx.backward(ctx, g)
            # Reject missing or extra entries before pairing parents and contributions.
            if not isinstance(parts, tuple) or len(parts) != len(ctx.parents):
                raise ValueError("Expected one gradient per tensor input")
            for parent, part in zip(ctx.parents, parts):
                # Skip constants while still using their values in local rules.
                if not parent.requires_grad or part is None:
                    continue
                # Restore parent precision if the forward mixed floating types.
                part = be.asarray(part, dtype=parent.dtype)
                if part.shape != parent.shape:
                    raise ValueError("Local gradient shape must match its parent")
                # Use out-of-place addition because the first edge may be a shared view.
                if parent in pending:
                    # Scalar arithmetic can otherwise return a scalar instead of shape () storage.
                    part = be.asarray(pending[parent] + part, dtype=parent.dtype)
                pending[parent] = part

    def _coerce(self, other):
        # Python numbers inherit the tensor precision and remain constant leaves.
        return other if isinstance(other, Tensor) else Tensor(other, dtype=self.dtype)

    def __add__(self, other):
        """Broadcast X + Y and sum G over each operand's replicated axes."""
        # Preserve operand order for the saved parent tuple.
        return elementwise.Add.apply(self, self._coerce(other))

    def __radd__(self, other):
        """Broadcast Y + X with the same addition adjoint."""
        # A constant left operand carries no gradient.
        return elementwise.Add.apply(self._coerce(other), self)

    def __mul__(self, other):
        """Broadcast X*Y and reduce G*Y and G*X to the input shapes."""
        # Let the operation retain both factors for the product rule.
        return elementwise.Mul.apply(self, self._coerce(other))

    def __rmul__(self, other):
        """Broadcast Y*X and reduce G*Y to X's shape."""
        # Preserve the original left factor in the graph.
        return elementwise.Mul.apply(self._coerce(other), self)

    def sum(self, axis=None, keepdims=False):
        """Sum selected axes, optionally retaining unit axes. Backward broadcasts G."""
        # Pass axis information as metadata outside the differentiable edges.
        return reduce.Sum.apply(self, axis=axis, keepdims=keepdims)

    def __sub__(self, other):
        """Broadcast X-Y. Sum G and -G to the respective input shapes."""
        return elementwise.Sub.apply(self, self._coerce(other))

    def __rsub__(self, other):
        """Broadcast X-Y. Sum G and -G to the respective input shapes."""
        return elementwise.Sub.apply(self._coerce(other), self)

    def __truediv__(self, other):
        """Broadcast X/Y. Reduce G/Y and -G*X/Y^2 to the input shapes."""
        return elementwise.Div.apply(self, self._coerce(other))

    def __rtruediv__(self, other):
        """Broadcast X/Y. Reduce G/Y and -G*X/Y^2 to the input shapes."""
        # A reflected quotient differentiates the denominator.
        return elementwise.Div.apply(self._coerce(other), self)

    def __pow__(self, other):
        """Broadcast X**Y with slopes Y*X**(Y-1) and X**Y*log(X)."""
        return elementwise.Pow.apply(self, self._coerce(other))

    def __rpow__(self, other):
        """Broadcast X**Y with slopes Y*X**(Y-1) and X**Y*log(X)."""
        # The trainable exponent needs the logarithm of the constant base.
        return elementwise.Pow.apply(self._coerce(other), self)

    def __neg__(self):
        """Return -X with unchanged shape and derivative -G."""
        return elementwise.Neg.apply(self)

    def exp(self):
        """Return exp(X) with unchanged shape and derivative G*exp(X)."""
        return elementwise.Exp.apply(self)

    def log(self):
        """Return log(X) with unchanged shape and derivative G/X."""
        return elementwise.Log.apply(self)

    def sqrt(self):
        """Return sqrt(X) with unchanged shape and derivative G/(2*sqrt(X))."""
        return elementwise.Sqrt.apply(self)

    def abs(self):
        """Return abs(X) with unchanged shape and derivative G*sign(X)."""
        return elementwise.Abs.apply(self)

    # The built-in abs uses the same zero subgradient as the method.
    __abs__ = abs

    def mean(self, axis=None, keepdims=False):
        """Average selected axes. Expand G/N to the original shape."""
        return reduce.Mean.apply(self, axis=axis, keepdims=keepdims)

    def max(self, axis=None, keepdims=False):
        """Reduce by maximum. Route G to the first winner per group in C order."""
        return reduce.Max.apply(self, axis=axis, keepdims=keepdims)

    def var(self, axis=None, keepdims=False):
        """Reduce by population variance. Expand 2G*(X-mean)/N to X's shape."""
        return reduce.Var.apply(self, axis=axis, keepdims=keepdims)

    def reshape(self, *shape):
        """Reshape S to T with equal element count. Backward restores S."""
        # Accept both a single tuple and separate dimension arguments.
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        return shape_ops.Reshape.apply(self, shape=shape)

    def flatten(self):
        """Map S to (size,) and reshape G to S in backward."""
        # Reuse the same inverse as any other reshape.
        return self.reshape(-1)

    def transpose(self, *axes):
        """Permute the axes of S. Backward applies the inverse permutation."""
        # Support a tuple or positional axes, with full reversal by default.
        if len(axes) == 1 and isinstance(axes[0], (list, tuple)):
            axes = tuple(axes[0])
        elif not axes:
            axes = tuple(reversed(range(self.ndim)))
        return shape_ops.Transpose.apply(self, axes=axes)

    @property
    def T(self):
        """Reverse S and reverse the gradient dimensions in backward."""
        # Keep the shorthand differentiable through the same transpose rule.
        return self.transpose()

    def __getitem__(self, index):
        """Return X[index] and scatter-add G into a buffer shaped like X."""
        # Indices describe fixed positions and carry no derivative.
        return shape_ops.GetItem.apply(self, index=index)

    def __matmul__(self, other):
        """Contract (M,K) @ (K,N) with adjoints G @ B.T and A.T @ G."""
        return linalg.MatMul.apply(self, self._coerce(other))

    def __rmatmul__(self, other):
        """Contract (M,K) @ (K,N) with adjoints G @ B.T and A.T @ G."""
        return linalg.MatMul.apply(self._coerce(other), self)

    def relu(self):
        """Return max(0,X) with unchanged shape and derivative G*(X>0)."""
        return activations.ReLU.apply(self)

    def sigmoid(self):
        """Return Y=1/(1+exp(-X)) with unchanged shape and derivative G*Y*(1-Y)."""
        return activations.Sigmoid.apply(self)

    def tanh(self):
        """Return Y=tanh(X) with unchanged shape and derivative G*(1-Y^2)."""
        return activations.Tanh.apply(self)

    def softmax(self, axis=-1):
        """Return normalized exp(X) with unchanged shape and derivative P*(G-sum(G*P))."""
        return activations.Softmax.apply(self, axis=axis)

    def log_softmax(self, axis=-1):
        """Return log probabilities with unchanged shape and derivative G-P*sum(G)."""
        return activations.LogSoftmax.apply(self, axis=axis)

    def to_dot(self) -> str:
        """Describe X's graph, shapes and dtypes in DOT. No derivative is evaluated."""
        # Stable visit numbers avoid memory addresses and preserve shared nodes.
        order = self._topology()
        ids = {node: i for i, node in enumerate(order)}
        # Distinguish arrays from operations using both shape and color.
        lines = [
            "digraph Avalanche {",
            '  graph [rankdir=TB, bgcolor="white", ranksep=0.28, nodesep=0.5, pad=0.25];',
            '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=12,'
            ' margin="0.18,0.10", color="#AAC4D8", fontcolor="#133250"];',
            '  edge [color="#42657E", fontname="Arial", fontsize=10, fontcolor="#42657E",'
            ' penwidth=1.3, arrowsize=0.7];',
        ]
        for i, node in enumerate(order):
            # Label gradients by requirement, without downloading any numerical values.
            role = "Tensor" if node.requires_grad else "Constant"
            label = f"{role} {i}   {node.shape}\\n{node.dtype}"
            color = "#D9F5E7" if node is self else "#EFF6FC"
            lines.append(f'  t{i} [label="{label}", fillcolor="{color}"];')
            # A leaf has no generating operation.
            ctx = node._ctx
            if ctx is None:
                continue
            # Keep one operation vertex for every invocation of a local rule.
            name = type(ctx).__name__
            lines.append(f'  f{i} [label="{name}", shape=ellipse, fillcolor="#173D60",'
                         ' fontcolor="white", color="#173D60"];')
            # Repeated arguments need distinct edges even if their source is identical.
            for slot, parent in enumerate(ctx.parents):
                lines.append(f'  t{ids[parent]} -> f{i} [label=" {slot}"];')
            lines.append(f"  f{i} -> t{i};")
        # The same graph yields the same text before and after backward.
        return "\n".join([*lines, "}"])
