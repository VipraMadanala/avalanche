"""Local array rules for pointwise arithmetic."""

# Use one shared adjoint for replicated dimensions.
from avalanche import backend as be
from avalanche.function import Function, unbroadcast


class Add(Function):
    """X + Y broadcasts to T. Each input receives G summed to its own shape."""

    @staticmethod
    def forward(ctx, x, y):
        """Return the broadcast sum. Backward requires only the original shapes."""
        # No need to save full input arrays for a constant unit derivative.
        ctx.save(x.shape, y.shape)
        return x + y

    @staticmethod
    def backward(ctx, grad):
        """Map G in T to sum-to-X(G) and sum-to-Y(G)."""
        # The two operands may have broadcast along different axes.
        sx, sy = ctx.saved
        return unbroadcast(grad, sx), unbroadcast(grad, sy)


class Mul(Function):
    """X*Y broadcasts to T. Reduce G*Y and G*X to the respective input shapes."""

    @staticmethod
    def forward(ctx, x, y):
        """Return the broadcast product. Each local slope is the other factor."""
        # Both values matter even when one operand is constant.
        ctx.save(x, y)
        return x * y

    @staticmethod
    def backward(ctx, grad):
        """Return the two product-rule terms after reversing broadcast copies."""
        # Multiply before summing so different copies can have different weights.
        x, y = ctx.saved
        return unbroadcast(grad*y, x.shape), unbroadcast(grad*x, y.shape)


class Sub(Function):
    """Broadcast X-Y to T. Sum G to X and -G to Y."""

    @staticmethod
    def forward(ctx, x, y):
        """Compute the broadcast difference with slopes +1 and -1."""
        # Only the shapes are needed to reduce the signed contributions.
        ctx.save(x.shape, y.shape)
        return x - y

    @staticmethod
    def backward(ctx, grad):
        """Reduce G and -G to the original shapes."""
        # Increasing the subtrahend decreases the output.
        sx, sy = ctx.saved
        return unbroadcast(grad, sx), unbroadcast(-grad, sy)


class Neg(Function):
    """Y = -X preserves shape and reverses the sign of G."""

    @staticmethod
    def forward(ctx, x):
        """Return -X with constant slope -1 in every coordinate."""
        # A constant slope requires no saved array.
        return -x

    @staticmethod
    def backward(ctx, grad):
        """Return -G with unchanged shape."""
        # Unary operations return a one-entry tuple.
        return (-grad,)


class Div(Function):
    """Broadcast X/Y. Reduce G/Y and -G*X/Y^2 to the original shapes."""

    @staticmethod
    def forward(ctx, x, y):
        """Compute the quotient in the common shape for nonzero denominators."""
        # Save the quotient to avoid squaring the denominator during backward.
        out = x / y
        ctx.save(x.shape, y, out)
        return out

    @staticmethod
    def backward(ctx, grad):
        """Sum G/Y to X and -(G/Y)*(X/Y) to Y."""
        # Reuse the numerator slope in the denominator derivative.
        shape, y, out = ctx.saved
        dx = grad / y
        return unbroadcast(dx, shape), unbroadcast(-dx*out, y.shape)


class Pow(Function):
    """Broadcast X**Y. Slopes are Y*X**(Y-1) and X**Y*log(X) for X>0."""

    @staticmethod
    def forward(ctx, x, y):
        """Compute X**Y and retain its value for differentiable exponents."""
        # Constant integral exponents also allow negative bases.
        out = be.xp.power(x, y)
        ctx.save(x, y, out)
        return out

    @staticmethod
    def backward(ctx, grad):
        """Reduce G times each requested power derivative to its operand shape."""
        # Avoid evaluating undefined slopes for constant operands.
        x, y, out = ctx.saved
        dx = dy = None
        if ctx.parents[0].requires_grad:
            # X**0 is constant even at X=0. Avoid evaluating 0**(-1).
            base = be.xp.where(y == 0, 1, x)
            dx = unbroadcast(grad*y*be.xp.power(base, y-1), x.shape)
        if ctx.parents[1].requires_grad:
            # For a zero base and positive exponent the exponent slope is zero.
            base = be.xp.where((x == 0) & (y > 0), 1, x)
            dy = unbroadcast(grad*out*be.xp.log(base), y.shape)
        return dx, dy


class Exp(Function):
    """Shape-preserving Y = exp(X). Backward returns G*Y."""

    @staticmethod
    def forward(ctx, x):
        """Compute exp(X) in X's shape and retain the local slope information."""
        # The output itself is the exponential slope.
        y = be.xp.exp(x)
        ctx.save(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        """Return G*Y in the original input shape."""
        value, = ctx.saved
        return (grad * value,)


class Log(Function):
    """Shape-preserving Y = log(X). Backward returns G/X."""

    @staticmethod
    def forward(ctx, x):
        """Compute log(X) in X's shape and retain the local slope information."""
        # Recover the reciprocal slope from the positive input.
        y = be.xp.log(x)
        ctx.save(x)
        return y

    @staticmethod
    def backward(ctx, grad):
        """Return G/X in the original input shape."""
        value, = ctx.saved
        return (grad / value,)


class Sqrt(Function):
    """Shape-preserving Y = sqrt(X). Backward returns G/(2Y)."""

    @staticmethod
    def forward(ctx, x):
        """Compute sqrt(X) in X's shape and retain the local slope information."""
        # Reuse the root instead of recomputing it.
        y = be.xp.sqrt(x)
        ctx.save(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        """Return G/(2Y) in the original input shape."""
        value, = ctx.saved
        return (grad / (2*value),)


class Abs(Function):
    """Shape-preserving Y = abs(X). Backward returns G*sign(X)."""

    @staticmethod
    def forward(ctx, x):
        """Compute abs(X) in X's shape and retain the local slope information."""
        # The input sign selects the branch, including zero slope at zero.
        y = be.xp.abs(x)
        ctx.save(x)
        return y

    @staticmethod
    def backward(ctx, grad):
        """Return G*sign(X) in the original input shape."""
        value, = ctx.saved
        return (grad * be.xp.sign(value),)
