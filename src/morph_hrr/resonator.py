"""Linearithmic O(D log D) Kronecker Clean-Up and Noise-Injected Phase-Equivariant Resonator.

Implements two Phase 1/3 VSA breakthroughs:
1. KroneckerCodebook (Liu, Qiu, Khan, Katz, arXiv:2506.15793):
   Structured orthogonal and overcomplete multi-block codebooks parameterized
   by only k = log2(D) angles per block (O(log D) storage), with O(D) vector
   materialization and exact O(D log D) Kronecker transpose clean-up.
2. NoiseInjectedResonator (IBM Research Role of Noise in Factorizers +
   Kumar arXiv:2606.24948 phase-equivariant complex normalization):
   Solves multi-factor VSA factorization z = f_1 * f_2 * ... * f_F without
   combinatorial M^F search, combining annealed noise injection to escape
   limit cycles with phase-equivariant Fourier normalization to prevent
   spectral collapse across chained bindings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .backends import (
    _ensure_backend,
    from_numpy,
    infer_backend,
    l2_normalize,
    rfft_bind,
    rfft_unbind,
    to_numpy,
)


def scrambled_hrr_ops(dim: int, seed: int = 0) -> tuple[Callable[[Any, Any], Any], Callable[[Any, Any], Any]]:
    """Return conjugated ``(bind_fn, unbind_fn)`` that decorrelate structured codebooks.

    Conjugates ``rfft_bind`` / ``rfft_unbind`` by a deterministic signed
    permutation ``P_s(x) = x[perm] * signs`` in O(D) time. This breaks dyadic
    spectral concentration in ``KroneckerCodebook`` atoms so F-way chained
    bindings preserve full dimensionality D without altering codebook storage.
    """
    rng = np.random.default_rng(int(seed) + 4242)
    perm = rng.permutation(int(dim))
    inv_perm = np.argsort(perm)
    signs = rng.choice((-1.0, 1.0), size=int(dim)).astype(np.float32)

    def _bind(a: Any, b: Any) -> Any:
        an = np.asarray(to_numpy(a), dtype=np.float32)
        bn = np.asarray(to_numpy(b), dtype=np.float32)
        out = rfft_bind(an[..., perm] * signs, bn[..., perm] * signs) * signs
        return out[..., inv_perm]

    def _unbind(bound: Any, key: Any) -> Any:
        bn = np.asarray(to_numpy(bound), dtype=np.float32)
        kn = np.asarray(to_numpy(key), dtype=np.float32)
        out = rfft_unbind(bn[..., perm] * signs, kn[..., perm] * signs) * signs
        return out[..., inv_perm]

    return _bind, _unbind


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _phase_equivariant_complex_normalize(
    x: np.ndarray,
    eps: float = 1e-8,
    phase_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Project real vector onto unit-magnitude Fourier spectrum (phase-equivariant).

    Preserves the exact phase of every Fourier frequency bin while flattening
    spectral amplitudes to unity, preventing spectral collapse across F-way
    chained bindings without introducing non-equivariant softmax distortion.
    """
    dim = x.shape[-1]
    spec = np.fft.rfft(x.astype(np.float64), axis=-1)
    mag = np.abs(spec)
    unit_spec = np.where(mag > eps, spec / np.maximum(mag, eps), 1.0 + 0.0j)

    # DC and Nyquist (if dim even) must stay real (+/-1) for real irfft.
    unit_spec[..., 0] = np.where(unit_spec[..., 0].real >= 0.0, 1.0 + 0.0j, -1.0 + 0.0j)
    if dim % 2 == 0:
        unit_spec[..., -1] = np.where(unit_spec[..., -1].real >= 0.0, 1.0 + 0.0j, -1.0 + 0.0j)

    if phase_noise_std > 0.0 and rng is not None:
        inner_slice = slice(1, -1) if dim % 2 == 0 else slice(1, None)
        n_inner = unit_spec[..., inner_slice].shape[-1]
        if n_inner > 0:
            dtheta = rng.normal(0.0, phase_noise_std, size=n_inner)
            unit_spec[..., inner_slice] = unit_spec[..., inner_slice] * np.exp(1j * dtheta)

    out = np.fft.irfft(unit_spec, n=dim, axis=-1)
    norm = float(np.linalg.norm(out))
    if norm > eps:
        out = out / norm
    return out.astype(np.float32)


class KroneckerCodebook:
    """O(log D)-storage orthogonal & multi-block codebook with O(D log D) clean-up.

    Constructs each block as a Kronecker product of k = log2(D) 2x2 orthogonal
    rotation matrices:
        C_b = Q_{b,0} (x) Q_{b,1} (x) ... (x) Q_{b,k-1},  Q_{b,j} in SO(2).

    Each codebook vector c_i (for index i in 0..dim-1 within block b) is the
    i-th column of C_b, computed on the fly in O(D) time. Clean-up computes
    all inner products C^T y in k = log2(D) butterfly stages in O(N log D) time.
    """

    def __init__(
        self,
        dim: int = 2048,
        seed: int = 0,
        num_blocks: int = 1,
        num_symbols: int | None = None,
        dtype: str = "float32",
    ) -> None:
        if not _is_power_of_two(int(dim)) or int(dim) < 2:
            raise ValueError(f"dim must be a power of 2 >= 2, got {dim}")
        if int(num_blocks) < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")

        self.dim = int(dim)
        self.k = self.dim.bit_length() - 1
        self.seed = int(seed)
        self.num_blocks = int(num_blocks)
        self.max_symbols = self.num_blocks * self.dim
        self.num_symbols = self.max_symbols if num_symbols is None else int(num_symbols)
        if not (1 <= self.num_symbols <= self.max_symbols):
            raise ValueError(
                f"num_symbols ({self.num_symbols}) must be in [1, {self.max_symbols}]"
            )
        self.dtype = np.dtype(dtype)

        # Sample angles away from multiples of pi/2 so every atom is dense and
        # holographic; stratify across blocks for low inter-block coherence.
        rng = np.random.default_rng(self.seed)
        angles = np.empty((self.num_blocks, self.k), dtype=np.float64)
        golden = (math.sqrt(5.0) - 1.0) * 0.5
        for b in range(self.num_blocks):
            quadrants = rng.integers(0, 4, size=self.k)
            base_offset = ((b * golden) % 1.0) * (math.pi * 0.25)
            local = (math.pi / 8.0) + rng.uniform(0.0, math.pi * 0.25, size=self.k)
            if b > 0:
                # Shift away from block 0 to reduce worst-case cross-block coherence.
                local = (math.pi / 8.0) + ((local - math.pi / 8.0 + base_offset) % (math.pi * 0.25))
            angles[b] = quadrants * (math.pi * 0.5) + local

        self.angles = angles.astype(self.dtype)
        self.cos = np.cos(angles).astype(self.dtype)
        self.sin = np.sin(angles).astype(self.dtype)
        self._torch_tables: tuple[Any, Any] | None = None

    def __len__(self) -> int:
        return self.num_symbols

    def __getitem__(self, idx: int | slice | Sequence[int] | np.ndarray) -> np.ndarray:
        if isinstance(idx, (int, np.integer)):
            return self.vector(int(idx))
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.num_symbols)
            return np.stack([self.vector(i) for i in range(start, stop, step)], axis=0)
        indices = np.asarray(idx, dtype=np.int64)
        return np.stack([self.vector(int(i)) for i in indices.ravel()], axis=0).reshape(
            *indices.shape, self.dim
        )

    @property
    def parameter_count(self) -> int:
        """Number of scalar angle parameters stored: num_blocks * log2(dim)."""
        return int(self.angles.size)

    @property
    def parameter_bytes(self) -> int:
        """Byte footprint of stored Kronecker parameters."""
        return int(self.angles.nbytes)

    @property
    def dense_bytes(self) -> int:
        """Equivalent byte size of a dense (num_symbols, dim) codebook."""
        return int(self.num_symbols * self.dim * self.dtype.itemsize)

    @property
    def compression_ratio(self) -> float:
        """Compression ratio relative to an explicit dense float codebook."""
        return float(self.dense_bytes) / float(max(1, self.parameter_bytes))

    def vector(self, index: int) -> np.ndarray:
        """Materialize codebook atom ``index`` on the fly in O(D) time."""
        idx = int(index)
        if idx < 0:
            idx += self.num_symbols
        if idx < 0 or idx >= self.num_symbols:
            raise IndexError(f"Index {index} out of range for {self.num_symbols} symbols")

        block = idx // self.dim
        local = idx % self.dim
        c_row = self.cos[block]
        s_row = self.sin[block]

        v = np.ones((1,), dtype=np.float64)
        for j in range(self.k):
            bit = (local >> (self.k - 1 - j)) & 1
            c = float(c_row[j])
            s = float(s_row[j])
            col = np.array([-s, c], dtype=np.float64) if bit else np.array([c, s], dtype=np.float64)
            v = (v[:, None] * col[None, :]).reshape(-1)
        return v.astype(self.dtype, copy=False)

    def materialize(self) -> np.ndarray:
        """Materialize the full dense (num_symbols, dim) matrix (for verification/small D)."""
        blocks = []
        remaining = self.num_symbols
        for b in range(self.num_blocks):
            take = min(self.dim, remaining)
            mat = np.ones((1, 1), dtype=np.float64)
            for j in range(self.k):
                c = float(self.cos[b, j])
                s = float(self.sin[b, j])
                q = np.array([[c, -s], [s, c]], dtype=np.float64)
                mat = np.kron(mat, q)
            # Columns of C_b are codebook vectors; transpose so rows are atoms.
            blocks.append(mat.T[:take])
            remaining -= take
            if remaining <= 0:
                break
        return np.concatenate(blocks, axis=0).astype(self.dtype, copy=False)

    def _butterfly_numpy(
        self,
        x: np.ndarray,
        cos_row: np.ndarray,
        sin_row: np.ndarray,
        transpose: bool,
    ) -> np.ndarray:
        prefix = x.shape[:-1]
        dim = self.dim
        y = np.asarray(x, dtype=self.dtype)
        for j in range(self.k):
            stride = 1 << (self.k - 1 - j)
            c = cos_row[j]
            s = sin_row[j]
            y_view = y.reshape(*prefix, dim // (2 * stride), 2, stride)
            a = y_view[..., 0, :]
            b = y_view[..., 1, :]
            out = np.empty_like(y_view)
            if transpose:
                out[..., 0, :] = c * a + s * b
                out[..., 1, :] = -s * a + c * b
            else:
                out[..., 0, :] = c * a - s * b
                out[..., 1, :] = s * a + c * b
            y = out.reshape(*prefix, dim)
        return y

    def _butterfly_torch(
        self,
        x: Any,
        cos_row: Any,
        sin_row: Any,
        transpose: bool,
    ) -> Any:
        import torch

        prefix = x.shape[:-1]
        dim = self.dim
        y = x
        for j in range(self.k):
            stride = 1 << (self.k - 1 - j)
            c = cos_row[j]
            s = sin_row[j]
            y_view = y.reshape(*prefix, dim // (2 * stride), 2, stride)
            a = y_view[..., 0, :]
            b = y_view[..., 1, :]
            if transpose:
                out0 = c * a + s * b
                out1 = -s * a + c * b
            else:
                out0 = c * a - s * b
                out1 = s * a + c * b
            y = torch.stack((out0, out1), dim=-2).reshape(*prefix, dim)
        return y

    def project(self, x: Any) -> Any:
        """Compute exact inner products C^T x across all blocks in O(N log D) time."""
        backend = infer_backend(x)
        if backend == "torch":
            import torch

            xf = _ensure_backend(x, "torch", "float32")
            cos_t = torch.from_numpy(self.cos.astype(np.float32)).to(xf.device)
            sin_t = torch.from_numpy(self.sin.astype(np.float32)).to(xf.device)
            outs = [
                self._butterfly_torch(xf, cos_t[b], sin_t[b], transpose=True)
                for b in range(self.num_blocks)
            ]
            res = outs[0] if self.num_blocks == 1 else torch.cat(outs, dim=-1)
            return res[..., : self.num_symbols]

        xf = np.asarray(to_numpy(x), dtype=self.dtype)
        outs = [
            self._butterfly_numpy(xf, self.cos[b], self.sin[b], transpose=True)
            for b in range(self.num_blocks)
        ]
        res = outs[0] if self.num_blocks == 1 else np.concatenate(outs, axis=-1)
        return res[..., : self.num_symbols]

    def forward(self, coeffs: Any) -> Any:
        """Synthesize C @ coeffs = sum_b C_b coeffs_b in O(N log D) time."""
        backend = infer_backend(coeffs)
        if backend == "torch":
            import torch

            cf = _ensure_backend(coeffs, "torch", "float32")
            if cf.shape[-1] < self.max_symbols:
                pad_width = self.max_symbols - cf.shape[-1]
                cf = torch.nn.functional.pad(cf, (0, pad_width))
            cos_t = torch.from_numpy(self.cos.astype(np.float32)).to(cf.device)
            sin_t = torch.from_numpy(self.sin.astype(np.float32)).to(cf.device)
            acc = None
            for b in range(self.num_blocks):
                sl = cf[..., b * self.dim : (b + 1) * self.dim]
                term = self._butterfly_torch(sl, cos_t[b], sin_t[b], transpose=False)
                acc = term if acc is None else acc + term
            return acc

        cf = np.asarray(to_numpy(coeffs), dtype=self.dtype)
        if cf.shape[-1] < self.max_symbols:
            pad_shape = (*cf.shape[:-1], self.max_symbols - cf.shape[-1])
            cf = np.concatenate((cf, np.zeros(pad_shape, dtype=self.dtype)), axis=-1)
        acc = None
        for b in range(self.num_blocks):
            sl = cf[..., b * self.dim : (b + 1) * self.dim]
            term = self._butterfly_numpy(sl, self.cos[b], self.sin[b], transpose=False)
            acc = term if acc is None else acc + term
        return acc

    def cleanup(
        self,
        noisy_vec: Any,
        top_k: int = 1,
        normalize_input: bool = True,
    ) -> tuple[Any, Any]:
        """Find top-k closest codebook indices and similarity scores in O(N log D) time.

        Args:
            noisy_vec: Query vector of shape (D,) or batch (..., D).
            top_k: Number of top matching indices to return.
            normalize_input: If True, L2-normalize query before projection so
                scores equal exact cosine similarities.

        Returns:
            ``(indices, scores)`` of shape ``(top_k,)`` or ``(..., top_k)``.
        """
        if top_k < 1 or top_k > self.num_symbols:
            raise ValueError(f"top_k ({top_k}) must be in [1, {self.num_symbols}]")

        backend = infer_backend(noisy_vec)
        vec = l2_normalize(noisy_vec) if normalize_input else noisy_vec
        scores = self.project(vec)

        if backend == "torch":
            import torch

            vals, idx = torch.topk(scores, k=top_k, dim=-1, largest=True, sorted=True)
            return idx, vals

        if top_k == 1:
            idx = np.argmax(scores, axis=-1, keepdims=True)
            vals = np.take_along_axis(scores, idx, axis=-1)
            return idx.astype(np.int64), vals.astype(self.dtype, copy=False)

        part = np.argpartition(-scores, kth=top_k - 1, axis=-1)[..., :top_k]
        part_scores = np.take_along_axis(scores, part, axis=-1)
        order = np.argsort(-part_scores, axis=-1)
        idx = np.take_along_axis(part, order, axis=-1)
        vals = np.take_along_axis(part_scores, order, axis=-1)
        return idx.astype(np.int64), vals.astype(self.dtype, copy=False)


@dataclass(frozen=True)
class ResonatorResult:
    """Detailed diagnostics from ``NoiseInjectedResonator.factorize(..., return_info=True)``."""

    indices: tuple[int, ...]
    score: float
    iters: int
    converged: bool
    history: tuple[float, ...]


class _CodebookAdapter:
    """Uniform wrapper over KroneckerCodebook and dense (M, D) array codebooks."""

    def __init__(self, cb: Any) -> None:
        self.is_kronecker = isinstance(cb, KroneckerCodebook)
        if self.is_kronecker:
            self.cb = cb
            self.dim = cb.dim
            self.size = cb.num_symbols
        else:
            arr = np.asarray(to_numpy(cb), dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(f"Dense codebook must be 2D (M, D), got shape {arr.shape}")
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            self.cb = (arr / np.maximum(norms, 1e-8)).astype(np.float32)
            self.size, self.dim = self.cb.shape

    def project(self, v: np.ndarray) -> np.ndarray:
        if self.is_kronecker:
            return self.cb.project(v)
        return self.cb @ v

    def synthesize(self, weights: np.ndarray) -> np.ndarray:
        if self.is_kronecker:
            return self.cb.forward(weights)
        return weights @ self.cb

    def atom(self, idx: int) -> np.ndarray:
        if self.is_kronecker:
            return self.cb.vector(idx)
        return self.cb[idx]

    def mean_vector(self) -> np.ndarray:
        if self.is_kronecker:
            return self.cb.forward(np.ones((self.size,), dtype=np.float32))
        return np.sum(self.cb, axis=0)


class NoiseInjectedResonator:
    """Annealed Noise-Injected & Phase-Equivariant VSA Resonator Factorizer.

    Recovers exact factor indices ``(idx_1, ..., idx_F)`` from a bound product
    ``z = f_1 * f_2 * ... * f_F`` without brute-force ``M^F`` search.

    Features:
    - Baseline noiseless resonator mode (``noise_std=0.0, phase_equivariant=False``)
    - Annealed noise injection (``cosine``, ``linear``, ``exponential``, ``constant``)
      plus stagnation-triggered attractor-escape kicks (IBM Research)
    - Phase-equivariant complex Fourier normalization (Kumar, arXiv:2606.24948)
      preserving unit spectral magnitude across F-way chained unbindings
    - Seamless support for both dense codebooks and O(D log D) KroneckerCodebooks
    """

    def __init__(
        self,
        codebooks: Sequence[Any],
        bind_fn: Callable[[Any, Any], Any] | None = None,
        unbind_fn: Callable[[Any, Any], Any] | None = None,
        max_iters: int = 50,
        noise_std: float = 0.05,
        noise_schedule: str = "cosine",
        phase_equivariant: bool = True,
        seed: int = 0,
    ) -> None:
        if len(codebooks) < 2:
            raise ValueError("NoiseInjectedResonator requires at least 2 codebooks")
        self.adapters = [_CodebookAdapter(cb) for cb in codebooks]
        dims = {ad.dim for ad in self.adapters}
        if len(dims) != 1:
            raise ValueError(f"All codebooks must share the same dim, got {dims}")
        self.dim = next(iter(dims))
        self.num_factors = len(self.adapters)

        self._use_default_hrr = bind_fn is None and unbind_fn is None
        self.bind_fn = rfft_bind if bind_fn is None else bind_fn
        self.unbind_fn = rfft_unbind if unbind_fn is None else unbind_fn
        self.max_iters = int(max_iters)
        self.noise_std = float(noise_std)
        self.noise_schedule = str(noise_schedule)
        if self.noise_schedule not in ("cosine", "linear", "exponential", "constant", "none"):
            raise ValueError(f"Unknown noise_schedule {noise_schedule!r}")
        self.phase_equivariant = bool(phase_equivariant)
        self.seed = int(seed)

    def _scheduled_noise(self, step: int) -> float:
        if self.noise_std <= 0.0 or self.noise_schedule == "none":
            return 0.0
        if self.max_iters <= 1:
            return self.noise_std
        t = min(1.0, max(0.0, float(step) / float(self.max_iters - 1)))
        if self.noise_schedule == "cosine":
            return self.noise_std * 0.5 * (1.0 + math.cos(math.pi * t))
        if self.noise_schedule == "linear":
            return self.noise_std * (1.0 - t)
        if self.noise_schedule == "exponential":
            return self.noise_std * math.exp(-5.0 * t)
        return self.noise_std

    def _bind_all(self, vecs: Sequence[np.ndarray]) -> np.ndarray:
        acc = vecs[0]
        for v in vecs[1:]:
            acc = self.bind_fn(acc, v)
        return np.asarray(to_numpy(acc), dtype=np.float32)

    def _norm_vec(
        self,
        v: np.ndarray,
        phase_noise: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if self.phase_equivariant and self._use_default_hrr:
            return _phase_equivariant_complex_normalize(
                v, phase_noise_std=phase_noise, rng=rng
            )
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            return (v / norm).astype(np.float32)
        return v.astype(np.float32)

    def _unbind_others(
        self,
        z: np.ndarray,
        estimates: list[np.ndarray],
        target_idx: int,
    ) -> np.ndarray:
        """Unbind all factors j != target_idx from z, respecting left/right order."""
        # For non-commutative binding, peel right factors first then left factors.
        # For commutative HRR, order does not affect the exact inverse.
        cur = z
        for j in range(self.num_factors - 1, target_idx, -1):
            cur = np.asarray(to_numpy(self.unbind_fn(cur, estimates[j])), dtype=np.float32)
        if target_idx > 0:
            left = estimates[0]
            for j in range(1, target_idx):
                left = np.asarray(to_numpy(self.bind_fn(left, estimates[j])), dtype=np.float32)
            # If commutative (default HRR), unbind(cur, left) recovers f_{target_idx}.
            cur = np.asarray(to_numpy(self.unbind_fn(cur, left)), dtype=np.float32)
        return cur

    def _activate_scores(
        self,
        scores: np.ndarray,
        step: int,
        rng: np.random.Generator,
        sigma: float,
    ) -> np.ndarray:
        """Map similarity scores to codebook combination weights."""
        if not self.phase_equivariant and sigma == 0.0:
            # Classic noiseless resonator activation: positive linear/thresholded projection.
            s = np.maximum(scores, 0.0)
            s_max = float(np.max(s))
            if s_max <= 0.0:
                return np.ones_like(scores) / float(len(scores))
            thresh = np.maximum(s - 0.25 * s_max, 0.0)
            norm = float(np.linalg.norm(thresh))
            return thresh / max(norm, 1e-8)

        # Phase-equivariant + noise-injected resonator activation:
        # Preserve multi-hypothesis superposition with soft-thresholded ReLU^p,
        # injecting annealed score noise so competing hypotheses can break out of
        # spurious attractors without premature hard pruning.
        s = scores.astype(np.float64, copy=True)
        if sigma > 0.0:
            scale = max(float(np.std(s)), 1e-4)
            s = s + rng.normal(0.0, sigma * scale * 3.0, size=s.shape)

        s_pos = np.maximum(s, 0.0)
        s_max = float(np.max(s_pos))
        if s_max <= 0.0:
            best = int(np.argmax(s))
            out = np.zeros_like(scores, dtype=np.float32)
            out[best] = 1.0
            return out

        # Gentle threshold that keeps strong candidates in superposition early
        # and sharpens smoothly as iterations advance.
        frac = min(1.0, float(step + 1) / float(max(1, self.max_iters)))
        thresh = np.maximum(s_pos - (0.20 + 0.15 * frac) * s_max, 0.0)
        power = 1.0 + 1.2 * frac
        w = thresh ** power
        norm = float(np.linalg.norm(w))
        if norm <= 1e-8:
            best = int(np.argmax(s))
            out = np.zeros_like(scores, dtype=np.float32)
            out[best] = 1.0
            return out
        return (w / norm).astype(np.float32)

    def factorize(
        self,
        target: Any,
        return_info: bool = False,
        convergence_threshold: float = 0.92,
    ) -> tuple[int, ...] | ResonatorResult:
        """Factorize bound composite ``target`` into ``(idx_1, ..., idx_F)``."""
        rng = np.random.default_rng(self.seed)
        z = np.asarray(to_numpy(target), dtype=np.float32)
        z_norm = float(np.linalg.norm(z))
        if z_norm > 1e-8:
            z = (z / z_norm).astype(np.float32)

        z_spec = np.fft.rfft(z.astype(np.float64)) if self._use_default_hrr else None

        def _init_estimates(randomize: bool = False) -> list[np.ndarray]:
            ests = []
            for ad in self.adapters:
                if randomize:
                    # Randomized positive superposition explores a new basin while
                    # keeping multi-hypothesis parallelism.
                    w = rng.uniform(0.0, 1.0, size=ad.size).astype(np.float32)
                    # Randomly mask ~30-50% of weights on restarts to break symmetry.
                    keep_prob = float(rng.uniform(0.4, 0.8))
                    mask = (rng.random(ad.size) < keep_prob).astype(np.float32)
                    if np.sum(mask) == 0:
                        mask[int(rng.integers(0, ad.size))] = 1.0
                    base = ad.synthesize(w * mask)
                else:
                    base = ad.mean_vector()
                    if self.noise_std > 0.0:
                        base = base + rng.normal(
                            0.0,
                            self.noise_std * 2.0 * float(np.linalg.norm(base)) / math.sqrt(self.dim),
                            size=self.dim,
                        ).astype(np.float32)
                ests.append(self._norm_vec(base))
            return ests

        estimates = _init_estimates(randomize=False)
        est_specs = (
            [np.fft.rfft(e.astype(np.float64)) for e in estimates]
            if self._use_default_hrr
            else None
        )

        best_indices = tuple(0 for _ in range(self.num_factors))
        best_score = -1.0
        history: list[float] = []
        recent_cands: list[tuple[int, ...]] = []
        stagnant_steps = 0
        converged = False
        iters_run = 0

        for step in range(self.max_iters):
            iters_run = step + 1
            sigma = self._scheduled_noise(step)
            cur_indices: list[int] = []

            for i, ad in enumerate(self.adapters):
                if self._use_default_hrr and est_specs is not None and z_spec is not None:
                    other_spec = np.ones_like(z_spec)
                    for j in range(self.num_factors):
                        if j != i:
                            other_spec = other_spec * est_specs[j]
                    unbound_spec = z_spec * np.conj(other_spec)
                    query_vec = np.fft.irfft(unbound_spec, n=self.dim).astype(np.float32)
                else:
                    query_vec = self._unbind_others(z, estimates, i)

                if sigma > 0.0 and not self.phase_equivariant:
                    query_vec = query_vec + rng.normal(
                        0.0, sigma * float(np.linalg.norm(query_vec)) / math.sqrt(self.dim), size=self.dim
                    ).astype(np.float32)

                scores = ad.project(query_vec)
                cur_indices.append(int(np.argmax(scores)))
                weights = self._activate_scores(scores, step, rng, sigma)
                new_est = ad.synthesize(weights)

                phase_sigma = sigma * 0.8 if (sigma > 0.0 and self.phase_equivariant) else 0.0
                new_est = self._norm_vec(new_est, phase_noise=phase_sigma, rng=rng)
                estimates[i] = new_est
                if est_specs is not None:
                    est_specs[i] = np.fft.rfft(new_est.astype(np.float64))

            cand = tuple(cur_indices)
            atoms = [self.adapters[i].atom(cand[i]) for i in range(self.num_factors)]
            recon = self._bind_all(atoms)
            recon_norm = float(np.linalg.norm(recon))
            sim = float(np.dot(z, recon) / max(recon_norm, 1e-8))
            history.append(sim)

            if sim > best_score:
                best_score = sim
                best_indices = cand

            if sim >= convergence_threshold:
                converged = True
                break

            # Detect fixed points and periodic limit cycles (e.g. 2-cycles / 3-cycles).
            if cand in recent_cands:
                stagnant_steps += 1
            else:
                stagnant_steps = 0
            recent_cands.append(cand)
            if len(recent_cands) > 6:
                recent_cands.pop(0)

            if self.noise_std > 0.0 and stagnant_steps >= 2 and sim < 0.72:
                # Escape spurious fixed point or limit cycle via randomized superposition restart.
                estimates = _init_estimates(randomize=True)
                if est_specs is not None:
                    est_specs = [np.fft.rfft(e.astype(np.float64)) for e in estimates]
                recent_cands.clear()
                stagnant_steps = 0

        if return_info:
            return ResonatorResult(
                indices=best_indices,
                score=best_score,
                iters=iters_run,
                converged=converged,
                history=tuple(history),
            )
        return best_indices
