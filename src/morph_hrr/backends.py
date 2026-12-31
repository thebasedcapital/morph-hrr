"""Multi-backend tensor primitives for morph-hrr (numpy, torch, mlx).

Provides dynamic backend detection, conversion helpers, and unified vector ops
(L2 normalization, rfft circular (de)convolution, Fast Walsh-Hadamard Transform,
and 2x2 block-orthogonal rotations) that run natively on whichever array type
is passed in.
"""
from __future__ import annotations

import importlib
from typing import Any

import numpy as np


def _try_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


_mx = _try_import("mlx.core")
_torch = _try_import("torch")

HAS_NUMPY: bool = True
HAS_MLX: bool = _mx is not None
HAS_TORCH: bool = _torch is not None

_VALID_BACKENDS = ("numpy", "torch", "mlx")


def available_backends() -> tuple[str, ...]:
    """Return the tuple of backend names available in the current environment."""
    out = ["numpy"]
    if HAS_TORCH:
        out.append("torch")
    if HAS_MLX:
        out.append("mlx")
    return tuple(out)


def resolve_backend(backend: str | None = "auto") -> str:
    """Resolve and validate a backend name ('auto', 'numpy', 'torch', or 'mlx')."""
    if backend is None or backend == "auto":
        return "mlx" if HAS_MLX else "numpy"
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; expected one of {_VALID_BACKENDS} or 'auto'.")
    if backend == "mlx" and not HAS_MLX:
        raise ImportError("Backend 'mlx' requested, but 'mlx.core' is not installed.")
    if backend == "torch" and not HAS_TORCH:
        raise ImportError("Backend 'torch' requested, but 'torch' is not installed.")
    return backend


def infer_backend(x: Any) -> str:
    """Infer the backend ('mlx', 'torch', or 'numpy') from an array/tensor object."""
    mod = type(x).__module__
    if mod.startswith("mlx"):
        return "mlx"
    if mod.startswith("torch"):
        return "torch"
    return "numpy"


def _infer_pair_backend(a: Any, b: Any) -> str:
    ba = infer_backend(a)
    bb = infer_backend(b)
    if ba == bb:
        return ba
    if "mlx" in (ba, bb):
        return "mlx"
    if "torch" in (ba, bb):
        return "torch"
    return "numpy"


def _resolve_dtype(backend: str, dtype: Any) -> Any:
    if dtype is None:
        return None
    if backend == "numpy":
        if isinstance(dtype, str):
            return np.dtype(dtype)
        return dtype
    if backend == "torch":
        if isinstance(dtype, _torch.dtype):
            return dtype
        name = np.dtype(dtype).name if not isinstance(dtype, str) else dtype
        return getattr(_torch, name)
    if backend == "mlx":
        if isinstance(dtype, _mx.Dtype):
            return dtype
        name = np.dtype(dtype).name if not isinstance(dtype, str) else dtype
        return getattr(_mx, name)
    return dtype


def to_numpy(x: Any) -> np.ndarray:
    """Convert a numpy, torch, or mlx array into a NumPy ndarray."""
    backend = infer_backend(x)
    if backend == "torch":
        return x.detach().cpu().numpy()
    if backend == "mlx":
        _mx.eval(x)
        return np.asarray(x)
    return np.asarray(x)


def from_numpy(arr: Any, backend: str = "auto", dtype: Any = None) -> Any:
    """Convert a NumPy-compatible array into the requested backend."""
    target = resolve_backend(backend)
    np_arr = np.asarray(arr)
    if target == "numpy":
        if dtype is not None:
            return np_arr.astype(_resolve_dtype("numpy", dtype), copy=False)
        return np_arr
    if target == "torch":
        t = _torch.from_numpy(np.ascontiguousarray(np_arr))
        if dtype is not None:
            t = t.to(_resolve_dtype("torch", dtype))
        return t
    # mlx
    m = _mx.array(np_arr)
    if dtype is not None:
        m = m.astype(_resolve_dtype("mlx", dtype))
    return m


def _ensure_backend(x: Any, backend: str, dtype: Any = "float32") -> Any:
    cur = infer_backend(x)
    if cur != backend:
        return from_numpy(to_numpy(x), backend, dtype=dtype)
    if dtype is None:
        return x
    if backend == "numpy":
        dt = _resolve_dtype("numpy", dtype)
        return x.astype(dt, copy=False) if isinstance(x, np.ndarray) else np.asarray(x, dtype=dt)
    if backend == "torch":
        return x.to(_resolve_dtype("torch", dtype))
    return x.astype(_resolve_dtype("mlx", dtype))


def l2_normalize(x: Any, eps: float = 1e-6) -> Any:
    """L2-normalize along the last axis in float32, preserving array backend."""
    backend = infer_backend(x)
    xf = _ensure_backend(x, backend, "float32")
    if backend == "numpy":
        denom = np.sqrt(np.sum(xf * xf, axis=-1, keepdims=True) + eps)
        return (xf / denom).astype(np.float32, copy=False)
    if backend == "torch":
        return xf / _torch.sqrt(_torch.sum(xf * xf, dim=-1, keepdim=True) + eps)
    return xf / _mx.sqrt(_mx.sum(xf * xf, axis=-1, keepdims=True) + eps)


def rfft_bind(a: Any, b: Any) -> Any:
    """Circular convolution along the last axis using real FFT (rfft/irfft)."""
    backend = _infer_pair_backend(a, b)
    af = _ensure_backend(a, backend, "float32")
    bf = _ensure_backend(b, backend, "float32")
    dim = af.shape[-1]
    if backend == "numpy":
        out = np.fft.irfft(np.fft.rfft(af, axis=-1) * np.fft.rfft(bf, axis=-1), n=dim, axis=-1)
        return out.astype(np.float32, copy=False)
    if backend == "torch":
        return _torch.fft.irfft(
            _torch.fft.rfft(af, dim=-1) * _torch.fft.rfft(bf, dim=-1), n=dim, dim=-1
        )
    return _mx.fft.irfft(
        _mx.fft.rfft(af, axis=-1) * _mx.fft.rfft(bf, axis=-1), n=dim, axis=-1
    )


def rfft_unbind(bound: Any, key: Any) -> Any:
    """Circular correlation along the last axis using real FFT (rfft/irfft)."""
    backend = _infer_pair_backend(bound, key)
    bf = _ensure_backend(bound, backend, "float32")
    kf = _ensure_backend(key, backend, "float32")
    dim = bf.shape[-1]
    if backend == "numpy":
        out = np.fft.irfft(
            np.fft.rfft(bf, axis=-1) * np.conj(np.fft.rfft(kf, axis=-1)), n=dim, axis=-1
        )
        return out.astype(np.float32, copy=False)
    if backend == "torch":
        return _torch.fft.irfft(
            _torch.fft.rfft(bf, dim=-1) * _torch.conj(_torch.fft.rfft(kf, dim=-1)), n=dim, dim=-1
        )
    return _mx.fft.irfft(
        _mx.fft.rfft(bf, axis=-1) * _mx.conj(_mx.fft.rfft(kf, axis=-1)), n=dim, axis=-1
    )


def _fwht_pow2(x: Any, backend: str, normalize: bool) -> Any:
    """Vectorized radix-2 FWHT in log2(D) butterfly stages for power-of-2 D."""
    dim = x.shape[-1]
    if dim <= 1:
        return x
    prefix = x.shape[:-1]
    y = x
    stride = 1
    while stride < dim:
        y = y.reshape(*prefix, dim // (2 * stride), 2, stride)
        a = y[..., 0, :]
        b = y[..., 1, :]
        if backend == "numpy":
            y = np.stack((a + b, a - b), axis=-2).reshape(*prefix, dim)
        elif backend == "torch":
            y = _torch.stack((a + b, a - b), dim=-2).reshape(*prefix, dim)
        else:
            y = _mx.stack((a + b, a - b), axis=-2).reshape(*prefix, dim)
        stride *= 2
    if normalize:
        scale = float(dim ** -0.5)
        y = y * scale
    return y


def fwht(x: Any, normalize: bool = True) -> Any:
    """Orthonormal Fast Walsh-Hadamard Transform along the last axis.

    Uses log2(D) vectorized butterfly stages for power-of-2 dimensions, and
    decomposes non-power-of-2 dimensions into exact orthogonal power-of-2 blocks
    so the transform remains self-inverse (fwht(fwht(x)) == x).
    """
    backend = infer_backend(x)
    xf = _ensure_backend(x, backend, "float32")
    dim = xf.shape[-1]
    if dim <= 1:
        return xf
    if backend == "numpy":
        from ._native import HAS_NATIVE, native_fwht

        if HAS_NATIVE:
            return native_fwht(xf, normalize=normalize)
    if (dim & (dim - 1)) == 0:
        return _fwht_pow2(xf, backend, normalize)

    # Binary decomposition into exact self-inverse power-of-2 Hadamard blocks.
    blocks = []
    offset = 0
    rem = dim
    while rem > 0:
        p = 1 << (rem.bit_length() - 1)
        blocks.append(_fwht_pow2(xf[..., offset : offset + p], backend, normalize))
        offset += p
        rem -= p
    if backend == "numpy":
        return np.concatenate(blocks, axis=-1)
    if backend == "torch":
        return _torch.cat(blocks, dim=-1)
    return _mx.concatenate(blocks, axis=-1)


def block2_rotate(x: Any, cos_theta: Any, sin_theta: Any) -> Any:
    """Apply 2x2 block-orthogonal rotations along the last axis.

    Pairs ``(x[..., 2k], x[..., 2k+1])`` are rotated by ``(cos_theta[..., k],
    sin_theta[..., k])``. If ``D`` is odd, the final coordinate is passed through
    unchanged.
    """
    backend = infer_backend(x)
    xf = _ensure_backend(x, backend, "float32")
    c = _ensure_backend(cos_theta, backend, "float32")
    s = _ensure_backend(sin_theta, backend, "float32")

    dim = xf.shape[-1]
    pairs = dim // 2
    if pairs == 0:
        return xf
    if backend == "numpy" and xf.size >= 1024:
        from ._native import HAS_NATIVE, native_block2_rotate

        if HAS_NATIVE:
            return native_block2_rotate(xf, c, s)

    even_len = 2 * pairs
    evens = xf[..., 0:even_len:2]
    odds = xf[..., 1:even_len:2]
    out_even = c * evens - s * odds
    out_odd = s * evens + c * odds

    prefix = xf.shape[:-1]
    if backend == "numpy":
        rotated = np.stack((out_even, out_odd), axis=-1).reshape(*prefix, even_len)
        if dim % 2 == 1:
            return np.concatenate((rotated, xf[..., -1:]), axis=-1)
        return rotated
    if backend == "torch":
        rotated = _torch.stack((out_even, out_odd), dim=-1).reshape(*prefix, even_len)
        if dim % 2 == 1:
            return _torch.cat((rotated, xf[..., -1:]), dim=-1)
        return rotated
    rotated = _mx.stack((out_even, out_odd), axis=-1).reshape(*prefix, even_len)
    if dim % 2 == 1:
        return _mx.concatenate((rotated, xf[..., -1:]), axis=-1)
    return rotated


def zeros(shape: tuple[int, ...], backend: str = "auto", dtype: Any = "float32") -> Any:
    """Allocate a zero tensor in the requested backend."""
    target = resolve_backend(backend)
    if target == "numpy":
        return np.zeros(shape, dtype=_resolve_dtype("numpy", dtype))
    if target == "torch":
        return _torch.zeros(shape, dtype=_resolve_dtype("torch", dtype))
    return _mx.zeros(shape, dtype=_resolve_dtype("mlx", dtype))


def roll_last(x: Any, shift: int) -> Any:
    """Circularly roll along the last axis in the array's native backend."""
    backend = infer_backend(x)
    if shift == 0:
        return x
    if backend == "numpy":
        return np.roll(x, shift, axis=-1)
    if backend == "torch":
        return _torch.roll(x, shifts=shift, dims=-1)
    return _mx.roll(x, shift=shift, axis=-1)
