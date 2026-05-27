"""Minimal ndarray automatic differentiation."""

from __future__ import annotations

import numpy as np


ArrayLike = float | list[float] | list[list[float]] | np.ndarray


class Tensor:
    """A NumPy-backed tensor that records operations for reverse-mode autograd."""

    def __init__(
        self,
        data: ArrayLike,
        _children: tuple["Tensor", ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.label = label

        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

    def __repr__(self) -> str:
        return f"Tensor(data={self.data}, grad={self.grad})"

    def __add__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other = _as_tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self + other

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self + (-_as_tensor(other))

    def __rsub__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return _as_tensor(other) + (-self)

    def __mul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other = _as_tensor(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += _unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += _unbroadcast(self.data * out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self * other

    def __truediv__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self * (_as_tensor(other) ** -1.0)

    def __rtruediv__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return _as_tensor(other) * (self**-1.0)

    def __pow__(self, exponent: float) -> "Tensor":
        out = Tensor(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            self.grad += exponent * (self.data ** (exponent - 1.0)) * out.grad

        out._backward = _backward
        return out

    def __matmul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other = _as_tensor(other)
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward() -> None:
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def __rmatmul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return _as_tensor(other) @ self

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def transpose(self, axes: tuple[int, ...] | None = None) -> "Tensor":
        out = Tensor(np.transpose(self.data, axes=axes), (self,), "transpose")

        def _backward() -> None:
            if axes is None:
                inverse_axes = None
            else:
                inverse_axes = np.argsort(axes)
            self.grad += np.transpose(out.grad, axes=inverse_axes)

        out._backward = _backward
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward() -> None:
            grad = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else axis
                axes = tuple(ax if ax >= 0 else ax + self.data.ndim for ax in axes)
                for ax in sorted(axes):
                    grad = np.expand_dims(grad, axis=ax)
            self.grad += np.broadcast_to(grad, self.data.shape)

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            count = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            axes = tuple(ax if ax >= 0 else ax + self.data.ndim for ax in axes)
            count = int(np.prod([self.data.shape[ax] for ax in axes]))
        return self.sum(axis=axis, keepdims=keepdims) / count

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t**2) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        s = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(s, (self,), "sigmoid")

        def _backward() -> None:
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Tensor":
        out = Tensor(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward() -> None:
            self.grad += (self.data > 0.0) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> "Tensor":
        e = np.exp(self.data)
        out = Tensor(e, (self,), "exp")

        def _backward() -> None:
            self.grad += e * out.grad

        out._backward = _backward
        return out

    def log(self) -> "Tensor":
        out = Tensor(np.log(self.data), (self,), "log")

        def _backward() -> None:
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1) -> "Tensor":
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exp_values = np.exp(shifted)
        probs = exp_values / np.sum(exp_values, axis=axis, keepdims=True)
        out = Tensor(probs, (self,), "softmax")

        def _backward() -> None:
            dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
            self.grad += probs * (out.grad - dot)

        out._backward = _backward
        return out

    def backward(self, grad: ArrayLike | None = None) -> None:
        """Backpropagate from this tensor through the recorded graph."""
        topo: list[Tensor] = []
        visited: set[Tensor] = set()

        def build_topo(tensor: Tensor) -> None:
            if tensor in visited:
                return
            visited.add(tensor)
            for child in tensor._prev:
                build_topo(child)
            topo.append(tensor)

        build_topo(self)

        for tensor in topo:
            tensor.grad = np.zeros_like(tensor.data)

        if grad is None:
            if self.data.size != 1:
                raise ValueError("grad must be provided when calling backward on a non-scalar Tensor")
            self.grad = np.ones_like(self.data)
        else:
            self.grad = np.array(grad, dtype=float)

        for tensor in reversed(topo):
            tensor._backward()


def _as_tensor(value: ArrayLike | Tensor) -> Tensor:
    if isinstance(value, Tensor):
        return value
    return Tensor(value)


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad
