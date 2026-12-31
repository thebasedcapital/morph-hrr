"""Generalized HRR (GHRR) via unit-quaternion SU(2) block binding.

Represents each D-dimensional hypervector (D divisible by 4) as D/4 quaternion
blocks (w, x, y, z). Binding is the block-wise Hamilton product, providing:
- Strict non-commutativity (a (*) b != b (*) a) for order sensitivity
- Exact norm preservation (||p q|| = ||p|| ||q||) with zero spectral collapse
- Exact local inverse q^{-1} = q^* / ||q||^2 without FFTs in O(D) ops
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .backends import (
    _ensure_backend,
    _infer_pair_backend,
    from_numpy,
    infer_backend,
    l2_normalize,
    resolve_backend,
    zeros,
)


def _check_dim(dim: int) -> int:
    if dim <= 0 or dim % 4 != 0:
        raise ValueError(f"GHRR dimension must be a positive multiple of 4, got {dim}")
    return dim // 4


def _hamilton_product(p: Any, q: Any, backend: str) -> Any:
    """Block-wise Hamilton product on arrays of shape (..., blocks, 4)."""
    w1, x1, y1, z1 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    w2, x2, y2, z2 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    if backend == "numpy":
        return np.stack((w, x, y, z), axis=-1)
    if backend == "torch":
        import torch

        return torch.stack((w, x, y, z), dim=-1)
    import mlx.core as mx

    return mx.stack((w, x, y, z), axis=-1)


def _quaternion_inverse(q: Any, backend: str) -> Any:
    """Block-wise quaternion inverse q^* / ||q||^2 on shape (..., blocks, 4)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    norm_sq = w * w + x * x + y * y + z * z + 1e-12
    inv_norm_sq = 1.0 / norm_sq
    if backend == "numpy":
        conj = np.stack((w, -x, -y, -z), axis=-1)
    elif backend == "torch":
        import torch

        conj = torch.stack((w, -x, -y, -z), dim=-1)
    else:
        import mlx.core as mx

        conj = mx.stack((w, -x, -y, -z), axis=-1)
    return conj * inv_norm_sq[..., None]


def ghrr_bind(a: Any, b: Any) -> Any:
    """Non-commutative unit-quaternion block binding along the last axis."""
    backend = _infer_pair_backend(a, b)
    af = _ensure_backend(a, backend, "float32")
    bf = _ensure_backend(b, backend, "float32")
    dim = af.shape[-1]
    if bf.shape[-1] != dim:
        raise ValueError(f"Mismatched dimensions: {dim} vs {bf.shape[-1]}")
    blocks = _check_dim(dim)

    p = af.reshape(*af.shape[:-1], blocks, 4)
    q = bf.reshape(*bf.shape[:-1], blocks, 4)
    out = _hamilton_product(p, q, backend)
    return out.reshape(*out.shape[:-2], dim)


def ghrr_unbind(bound: Any, key: Any) -> Any:
    """Right-unbinding inverse of ``ghrr_bind(a, key)``: ``bound (*) key^{-1}``."""
    backend = _infer_pair_backend(bound, key)
    bf = _ensure_backend(bound, backend, "float32")
    kf = _ensure_backend(key, backend, "float32")
    dim = bf.shape[-1]
    if kf.shape[-1] != dim:
        raise ValueError(f"Mismatched dimensions: {dim} vs {kf.shape[-1]}")
    blocks = _check_dim(dim)

    p = bf.reshape(*bf.shape[:-1], blocks, 4)
    q_inv = _quaternion_inverse(kf.reshape(*kf.shape[:-1], blocks, 4), backend)
    out = _hamilton_product(p, q_inv, backend)
    return out.reshape(*out.shape[:-2], dim)


def ghrr_make_unitary(dim: int, seed: int = 0, backend: str = "auto") -> Any:
    """Generate a vector of ``dim // 4`` independent uniform unit quaternions in SU(2)."""
    blocks = _check_dim(dim)
    target = resolve_backend(backend)
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(blocks, 4)).astype(np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = (q / np.maximum(norms, 1e-12)).reshape(dim).astype(np.float32)
    return from_numpy(q, target, dtype="float32")


def ghrr_make_codebook(
    dim: int = 2048,
    seed: int = 0,
    backend: str = "auto",
    vocab_size: int = 256,
) -> Any:
    """Generate a deterministic ``(vocab_size, dim)`` codebook of SU(2) unitary vectors."""
    blocks = _check_dim(dim)
    target = resolve_backend(backend)
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(vocab_size, blocks, 4)).astype(np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = (q / np.maximum(norms, 1e-12)).reshape(vocab_size, dim).astype(np.float32)
    return from_numpy(q, target, dtype="float32")


def ghrr_encode_bytes(data: bytes | bytearray | str, codebook: Any) -> Any:
    """Sequentially fold-bind ``data`` with non-commutative SU(2) quaternion products.

    Preserves full spectral flatness and distinguishes anagrams (``stop`` vs ``pots``).
    """
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    backend = infer_backend(codebook)
    dim = codebook.shape[-1]
    _check_dim(dim)
    if not raw:
        return zeros((dim,), backend=backend, dtype="float32")

    acc = _ensure_backend(codebook[raw[0]], backend, "float32")
    for b in raw[1:]:
        acc = ghrr_bind(acc, codebook[b])
    return l2_normalize(acc)
