"""Holographic Reduced Representation (HRR) primitives across numpy, torch, and mlx.

Binding and unbinding are circular (de)convolution in the real-FFT domain
(Plate, 1995), upgraded with rfft/irfft, unbiased DC/Nyquist unitary keys,
orthogonal banks, OSCRole dispatch, and non-forgetting HolographicContext.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .backends import (
    _ensure_backend,
    _infer_pair_backend,
    from_numpy,
    fwht,
    infer_backend,
    l2_normalize,
    resolve_backend,
    rfft_bind,
    rfft_unbind,
    zeros,
)

# Optional compiled MLX fast paths when MLX is available.
try:
    import mlx.core as _mx

    _mlx_rfft_bind = _mx.compile(rfft_bind)
    _mlx_rfft_unbind = _mx.compile(rfft_unbind)
except Exception:  # pragma: no cover - mlx absent on non-Apple platforms
    _mx = None
    _mlx_rfft_bind = None
    _mlx_rfft_unbind = None


def _is_osc_role(obj: Any) -> bool:
    return bool(getattr(obj, "_is_osc_role", False))


def normalize(x: Any, eps: float = 1e-6) -> Any:
    """L2-normalize along the last axis; upcast to float32 for stable math."""
    return l2_normalize(x, eps=eps)


def bind(a: Any, b: Any) -> Any:
    """Circular convolution along the last axis (real FFT)."""
    if _mlx_rfft_bind is not None and infer_backend(a) == "mlx" and infer_backend(b) == "mlx":
        return _mlx_rfft_bind(a, b)
    return rfft_bind(a, b)


def unbind(bound: Any, key: Any) -> Any:
    """Circular correlation (or OSCRole subspace unbinding when ``key`` is an OSCRole)."""
    if _is_osc_role(key):
        return key.unbind(bound)
    if _mlx_rfft_unbind is not None and infer_backend(bound) == "mlx" and infer_backend(key) == "mlx":
        return _mlx_rfft_unbind(bound, key)
    return rfft_unbind(bound, key)


def bundle(*vectors: Any, weights: Sequence[float] | None = None) -> Any:
    """Superpose vectors by normalized (optionally weighted) sum."""
    if not vectors:
        raise ValueError("bundle requires at least one vector")
    if weights is not None and len(weights) != len(vectors):
        raise ValueError(
            f"weights length ({len(weights)}) must match number of vectors ({len(vectors)})"
        )

    backend = "numpy"
    for v in vectors:
        vb = infer_backend(v)
        if vb == "mlx":
            backend = "mlx"
            break
        if vb == "torch":
            backend = "torch"

    acc = None
    for idx, v in enumerate(vectors):
        vf = _ensure_backend(v, backend, "float32")
        if weights is not None:
            vf = vf * float(weights[idx])
        acc = vf if acc is None else acc + vf
    return normalize(acc)


def cosine_similarity(a: Any, b: Any) -> Any:
    """Cosine similarity along the last axis (supports arrays and OSCRole objects)."""
    if _is_osc_role(a):
        a = a.vector
    if _is_osc_role(b):
        b = b.vector

    backend = _infer_pair_backend(a, b)
    na = normalize(_ensure_backend(a, backend, "float32"))
    nb = normalize(_ensure_backend(b, backend, "float32"))
    prod = na * nb
    if backend == "numpy":
        return np.sum(prod, axis=-1)
    if backend == "torch":
        import torch

        return torch.sum(prod, dim=-1)
    return _mx.sum(prod, axis=-1)


def make_unitary(dim: int, seed: int = 0, backend: str = "auto") -> Any:
    """Deterministic unitary vector with |FFT(v)| == 1.0 and unbiased DC/Nyquist signs."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    target = resolve_backend(backend)
    rng = np.random.default_rng(seed)

    spectrum = np.ones(dim, dtype=np.complex128)
    spectrum[0] = float(rng.choice((-1.0, 1.0)))
    half = dim // 2
    if dim % 2 == 0:
        if half > 1:
            phases = rng.uniform(0.0, 2.0 * np.pi, half - 1)
            spectrum[1:half] = np.exp(1j * phases)
            spectrum[half + 1 :] = np.conj(spectrum[1:half][::-1])
        if half >= 1:
            spectrum[half] = float(rng.choice((-1.0, 1.0)))
    else:
        if half >= 1:
            phases = rng.uniform(0.0, 2.0 * np.pi, half)
            spectrum[1 : half + 1] = np.exp(1j * phases)
            spectrum[half + 1 :] = np.conj(spectrum[1 : half + 1][::-1])

    vec = np.fft.ifft(spectrum).real
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return from_numpy(vec.astype(np.float32), target, dtype="float32")


def _welch_tight_frame(n: int, dim: int, rng: np.random.Generator, iters: int = 20) -> np.ndarray:
    """Construct a near-orthogonal Welch-tight frame of shape (n, dim) for n > dim."""
    welch_bound = math.sqrt((n - dim) / (dim * max(1, n - 1)))
    mat = rng.normal(size=(n, dim)).astype(np.float64)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-12)

    for _ in range(iters):
        gram = mat @ mat.T
        np.fill_diagonal(gram, 0.0)
        # Shrink off-diagonal coherence toward the Welch bound.
        over = np.abs(gram) > welch_bound
        gram[over] = np.sign(gram[over]) * welch_bound
        np.fill_diagonal(gram, 1.0)
        # Project back to rank-dim tight frame via top-dim eigenvectors of Gram.
        eigvals, eigvecs = np.linalg.eigh(gram)
        top_idx = np.argsort(eigvals)[-dim:]
        vals = np.maximum(eigvals[top_idx], 1e-9)
        mat = eigvecs[:, top_idx] * np.sqrt(vals)
        norms = np.linalg.norm(mat, axis=-1, keepdims=True)
        mat = mat / np.maximum(norms, 1e-12)
    return mat.astype(np.float32)


def make_orthogonal_bank(n: int, dim: int, seed: int = 0, backend: str = "auto") -> Any:
    """Generate ``n`` unit vectors of width ``dim`` that are mutually orthogonal (if n <= dim)
    or Welch-tight near-orthogonal (if n > dim).
    """
    if n <= 0 or dim <= 0:
        raise ValueError(f"n and dim must be positive, got n={n}, dim={dim}")
    target = resolve_backend(backend)
    rng = np.random.default_rng(seed)

    if n <= dim and (dim & (dim - 1)) == 0:
        # Exact Sylvester-Hadamard rows + Rademacher sign flips + random row permutation.
        perm = rng.permutation(dim)[:n]
        basis = np.zeros((n, dim), dtype=np.float32)
        basis[np.arange(n), perm] = 1.0
        col_signs = rng.choice((-1.0, 1.0), size=(1, dim)).astype(np.float32)
        row_signs = rng.choice((-1.0, 1.0), size=(n, 1)).astype(np.float32)
        bank = row_signs * (fwht(basis, normalize=True) * col_signs)
    elif n <= dim:
        # Exact thin QR orthogonalization for non-power-of-2 dim.
        raw = rng.normal(size=(dim, n)).astype(np.float64)
        q, r = np.linalg.qr(raw, mode="reduced")
        diag_signs = np.where(np.diag(r) >= 0, 1.0, -1.0)
        bank = (q * diag_signs).T.astype(np.float32)
    else:
        bank = _welch_tight_frame(n, dim, rng)

    return from_numpy(bank, target, dtype="float32")


class HolographicContext:
    """Non-forgetting (or controlled-decay) linear holographic context accumulator."""

    def __init__(self, dim: int, decay: float = 1.0, backend: str = "auto"):
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if not (0.0 < decay <= 1.0):
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        self.dim = int(dim)
        self.decay = float(decay)
        self.backend = resolve_backend(backend)
        self.state = zeros((self.dim,), backend=self.backend, dtype="float32")
        self.count: int = 0

    def add(self, token: Any, position_key: Any) -> "HolographicContext":
        """Bind ``token`` with ``position_key`` and accumulate into unnormalized state."""
        bound = _ensure_backend(bind(token, position_key), self.backend, "float32")
        if self.decay != 1.0 and self.count > 0:
            self.state = self.state * self.decay + bound
        else:
            self.state = self.state + bound
        self.count += 1
        return self

    def query(self, position_key: Any) -> Any:
        """Unbind ``position_key`` from ``state`` and return the normalized recovered token."""
        key = _ensure_backend(position_key, self.backend, "float32")
        return normalize(unbind(self.state, key))

    @property
    def vector(self) -> Any:
        """Normalized view of the accumulated holographic state."""
        return normalize(self.state)


def update_context(
    context: Any,
    token: Any,
    position_key: Any,
    step: int | None = None,
) -> Any:
    """Fold a token into a running context vector.

    When ``step`` is provided (0-indexed count of prior tokens), scales the
    normalized ``context`` by ``sqrt(step)`` before adding ``bind(token, position_key)``
    so all tokens retain equal SNR. Without ``step``, preserves legacy normalized sum.
    """
    backend = _infer_pair_backend(context, token)
    ctx_f = _ensure_backend(context, backend, "float32")
    bound = _ensure_backend(bind(token, position_key), backend, "float32")
    if step is not None:
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        if step == 0:
            return normalize(bound)
        return normalize(ctx_f * math.sqrt(float(step)) + bound)
    return normalize(ctx_f + bound)
